import CoreML
import Foundation
import os

/// Owned exclusively by the camera's serial frame queue. Models load once per worker.
nonisolated final class FrameBankTracker: @unchecked Sendable {
    struct Output {
        let logits: [Float]
        let presenceLogit: Float
        let encoderMS: Double
        let attentionMS: Double
        let decoderMS: Double
        let memoryMS: Double
        let frames: Int
    }
    var fastTensorCopies = true
    var reuseRotaryInputs = false
    private var rotaryInputs: (count: Int, cosine: MLMultiArray, sine: MLMultiArray)?
    let accelerated: Bool
    private let models: [String: MLModel]
    private let temporal: [Float]
    private let cosine: [Float]
    private let sine: [Float]
    private(set) var bank = FrameBankState()

    init(directory: URL, accelerated: Bool = false) throws {
        self.accelerated = accelerated
        var loaded = [String: MLModel]()
        let config = MLModelConfiguration()
        // Verification build: this is the placement validated against the Python reference.
        config.computeUnits = .cpuOnly
        for name in ["ImageFeatures", "BoxDecoder", "TrackDecoder", "MemoryAttention", "PromptMemoryEncoder", "MemoryEncoder"] {
            config.computeUnits = accelerated && ["ImageFeatures", "MemoryAttention"].contains(name) ? .cpuAndGPU : .cpuOnly
            let compiled = directory.appendingPathComponent(name + ".mlmodelc")
            let package = directory.appendingPathComponent(name + ".mlpackage")
            let url: URL
            if FileManager.default.fileExists(atPath: compiled.path) { url = compiled }
            else if FileManager.default.fileExists(atPath: package.path) { url = try MLModel.compileModel(at: package) }
            else { throw FrameBankError.missingResource(name) }
            loaded[name] = try MLModel(contentsOf: url, configuration: config)
        }
        models = loaded
        temporal = try Self.readFloats(directory.appendingPathComponent("memory_temporal_positions.f32"))
        cosine = try Self.readFloats(directory.appendingPathComponent("rotary_key_cos.f32"))
        sine = try Self.readFloats(directory.appendingPathComponent("rotary_key_sin.f32"))
        guard temporal.count == 448, cosine.count == 32768, sine.count == 32768 else {
            throw FrameBankError.invalidTensor("host constant dimensions")
        }
    }

    static func bundledDirectory() throws -> URL {
        for subdir in ["Models/FrameBank", "FrameBank", ""] {
            if let root = Bundle.main.resourceURL?.appendingPathComponent(subdir),
               FileManager.default.fileExists(atPath: root.appendingPathComponent("ImageFeatures.mlmodelc").path) {
                return root
            }
        }
        throw FrameBankError.missingResource("ImageFeatures.mlmodelc")
    }

    func reset() { bank.reset(); rotaryInputs = nil }

    /// No host state is committed until every prediction and output check succeeds.
    func process(image: MLMultiArray, box: [Float]) throws -> Output {
        do {
            let initial = bank.prompt == nil
            let t0 = Date.timeIntervalSinceReferenceDate
            let features = try predict("ImageFeatures", ["image": image])
            let pixel = try tensor(features, "pixel", count: 256 * 64 * 64)
            let high0 = try tensor(features, "high0", count: 32 * 256 * 256)
            let high1 = try tensor(features, "high1", count: 64 * 128 * 128)
            let t1 = Date.timeIntervalSinceReferenceDate
            var conditioned = pixel
            if !initial {
                let cached = reuseRotaryInputs && rotaryInputs?.count == bank.tokenCount ? rotaryInputs : nil
                let p = try bank.pack(temporal: temporal, cosine: cosine, sine: sine, includeRotary: cached == nil)
                let keyCos = try cached?.cosine ?? Self.array(p.cosine, shape: [1, p.count, 128])
                let keySin = try cached?.sine ?? Self.array(p.sine, shape: [1, p.count, 128])
                if reuseRotaryInputs { rotaryInputs = (p.count, keyCos, keySin) }
                let attention = try predict("MemoryAttention", [
                    "pixel": pixel,
                    "memory": Self.array(p.memory, shape: [1, p.count, 64]),
                    "memory_pos": Self.array(p.position, shape: [1, p.count, 64]),
                    "key_cos": keyCos,
                    "key_sin": keySin
                ])
                conditioned = try tensor(attention, "conditioned", count: 256 * 64 * 64)
            }
            let t2 = Date.timeIntervalSinceReferenceDate
            var decoderInputs = ["pixel": conditioned, "high0": high0, "high1": high1]
            if initial {
                guard box.count == 4, box.allSatisfy(\.isFinite), box[2] > box[0], box[3] > box[1]
                else { throw FrameBankError.invalidTensor("prompt box") }
                decoderInputs["coords"] = try Self.array(box, shape: [1, 2, 2])
            }
            let decoded = try predict(initial ? "BoxDecoder" : "TrackDecoder", decoderInputs)
            let mask = try tensor(decoded, "high_masks", count: 1024 * 1024)
            let score = try tensor(decoded, "score", count: 1)
            let pointer = try tensor(decoded, "ptr", count: 256)
            let t3 = Date.timeIntervalSinceReferenceDate
            let memory = try predict(initial ? "PromptMemoryEncoder" : "MemoryEncoder", [
                "pixel": pixel, "mask": mask, "score": score
            ])
            let memoryValues = try Self.values(tensor(memory, "memory", count: 512 * 64), fastPath: fastTensorCopies)
            let positions = try Self.values(tensor(memory, "memory_pos", count: 512 * 64), fastPath: fastTensorCopies)
            let pointerValues = try Self.values(pointer, fastPath: fastTensorCopies)
            let logits = try Self.values(tensor(decoded, "masks", count: 256 * 256), fastPath: fastTensorCopies)
            let scores = try Self.values(score, fastPath: fastTensorCopies)
            try bank.append(memory: memoryValues, position: positions, pointer: pointerValues)
            let t4 = Date.timeIntervalSinceReferenceDate
            return Output(logits: logits, presenceLogit: scores[0], encoderMS: (t1-t0)*1000,
                          attentionMS: (t2-t1)*1000, decoderMS: (t3-t2)*1000,
                          memoryMS: (t4-t3)*1000, frames: bank.nextIndex)
        } catch {
            reset()
            throw error
        }
    }

    private let signposter = OSSignposter(subsystem: "iPhone-SAM-ViT", category: "framebank")

    private func predict(_ name: String, _ inputs: [String: MLMultiArray]) throws -> MLFeatureProvider {
        let stage: StaticString
        switch name {
        case "ImageFeatures": stage = "encoder"
        case "MemoryAttention": stage = "memory_attention"
        case "BoxDecoder", "TrackDecoder": stage = "decoder"
        default: stage = "memory_encoder"
        }
        let interval = signposter.beginInterval(stage, id: signposter.makeSignpostID())
        defer { signposter.endInterval(stage, interval) }
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        guard let model = models[name] else { throw FrameBankError.missingResource(name) }
        return try model.prediction(from: provider)
    }

    private func tensor(_ provider: MLFeatureProvider, _ name: String, count: Int) throws -> MLMultiArray {
        guard let a = provider.featureValue(for: name)?.multiArrayValue,
              a.dataType == .float32, a.count == count else { throw FrameBankError.invalidTensor(name) }
        return a
    }

    static func array(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        guard values.count == shape.reduce(1, *), values.allSatisfy(\.isFinite)
        else { throw FrameBankError.invalidTensor("input") }
        let a = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float32)
        let ptr = a.dataPointer.assumingMemoryBound(to: Float.self)
        values.withUnsafeBufferPointer { ptr.update(from: $0.baseAddress!, count: values.count) }
        return a
    }

    /// Core ML outputs need not be contiguous. Honor physical strides when flattening.
    static func values(_ a: MLMultiArray, fastPath: Bool = true) throws -> [Float] {
        guard a.dataType == .float32 else { throw FrameBankError.invalidTensor("dtype") }
        let shape = a.shape.map(\.intValue), strides = a.strides.map(\.intValue)
        let ptr = a.dataPointer.assumingMemoryBound(to: Float.self)
        var expectedStride = 1
        var contiguous = true
        for d in shape.indices.reversed() {
            if shape[d] > 1 && strides[d] != expectedStride { contiguous = false }
            expectedStride *= shape[d]
        }
        if fastPath && contiguous {
            let result = Array(UnsafeBufferPointer(start: ptr, count: a.count))
            guard result.allSatisfy(\.isFinite) else { throw FrameBankError.invalidTensor("non-finite output") }
            return result
        }
        var result = [Float](repeating: 0, count: a.count)
        for i in 0..<a.count {
            var rest = i, offset = 0
            for d in shape.indices.reversed() {
                offset += (rest % shape[d]) * strides[d]
                rest /= shape[d]
            }
            result[i] = ptr[offset]
        }
        guard result.allSatisfy(\.isFinite) else { throw FrameBankError.invalidTensor("non-finite output") }
        return result
    }

    static func readFloats(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count % 4 == 0 else { throw FrameBankError.invalidTensor(url.lastPathComponent) }
        return data.withUnsafeBytes { bytes in
            stride(from: 0, to: bytes.count, by: 4).map {
                Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0, as: UInt32.self)))
            }
        }
    }
}
