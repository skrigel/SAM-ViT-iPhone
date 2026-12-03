import CoreImage
import CoreML
import CoreVideo
import QuartzCore
import os

/// Video tracking with a frame bank: EfficientViT-SAM-L0 (frozen) -> 3 trained adapters -> EdgeTAM memory attention
/// -> SAM 2 mask decoder, with a memory encoder writing every frame into a per-object bank.
///
/// Models (Models/FrameBank, exported by sam_quant/video/coreml/export_app_models.py):
///   FBEncoder        image 512x512 RGB, the frame *squashed* to a square (not letterboxed: the model was trained so)
///                    -> vision_feats 1x256x64x64, feat_s0 1x32x256x256, feat_s1 1x64x128x128
///   FBPromptDecoder  first frame: features + box (1x2x2 corners in the 1024 prompt square) -> low_res_mask, obj_ptr, object_score
///   FBMemAttention   later frames: vision_feats + bank (memory, memory_pos 1x3648x64, memory_mask 1x3648) -> pix_feat_with_mem
///   FBDecoder        pix_feat_with_mem + feat_s0/s1 -> low_res_mask 1x1x256x256, ious 1x3, obj_ptr 1x256, object_score 1x1
///   FBMemEncoder     vision_feats + low_res_mask + object_score + binarize -> mem_feats, mem_pos 1x512x64
///
/// Bank rows: slot 0 = prompt frame, slots 1...6 = frames t-6 ... t-1 (oldest first), then 16 object pointers x 4
/// tokens (prompt frame's, then t-1, t-2, ...). Empty rows are masked with -1e4, which is the same as SAM 2 leaving
/// absent frames out. Verified against PyTorch in sam_quant/video/coreml/sim_app_davis.py, which mirrors this file.
final class FrameBankTracker: @unchecked Sendable {

    struct Output {
        /// Translucent mask covering exactly the frame (the model works on the squashed frame, so stretch it over).
        let mask: CGImage?
        /// Bounding box of the mask in frame pixels (`.zero` if empty).
        let box: CGRect
        /// Probability that the object is visible this frame (sigmoid of the object score).
        let visible: Float
        let preprocessMS: Double
        let encoderMS: Double
        let memoryAttentionMS: Double
        let decoderMS: Double
        let memoryEncoderMS: Double
        let maskBoxMS: Double
    }

    static let side = 512
    static let promptSide: CGFloat = 1024
    private static let tokens = 512, recentSlots = 6, maxPointers = 16, dim = 64
    private static let rows = (1 + recentSlots) * tokens + 4 * maxPointers   // 3648

    private var encoder: MLModel?, promptDecoder: MLModel?, memoryAttention: MLModel?
    private var decoder: MLModel?, memoryEncoder: MLModel?
    private var tpos: [[Float]] = []        // 7 x 64, temporal position code by slot age
    private var emptyMask: Float = -1e4

    private let ci = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
    private var inputBuffer: CVPixelBuffer?

    // The bank, for the one tracked object.
    private var cond: (feats: [Float], pos: [Float], ptr: [Float])?
    private var recent: [(feats: [Float], pos: [Float])] = []   // oldest first, at most 6
    private var pointers: [[Float]] = []                         // newest first, at most 15
    private var memory: MLMultiArray?, memoryPos: MLMultiArray?, memoryMask: MLMultiArray?

    var isTracking: Bool { cond != nil }
    private(set) var loadMS: Double = 0
    private var encoderOnNeuralEngine = false

    // MARK: - Loading

    /// Which trained model set to load (all share the same inputs/outputs; sam_quant/video RESULTS.md).
    ///   full   L0 + adapters + 2-layer EdgeTAM memory attention (78.4 J&F, 88 ms/frame on an M1 Pro Mac)
    ///   sparse slim adapters + 1 layer, 8x8-window + sink self-attention (75.9 J&F, ~51 ms), ANE-safe encoder
    ///   pooled slim adapters + 1 layer on 2x2-pooled queries (73.9 J&F, ~44 ms), ANE-safe encoder
    enum Variant: String, CaseIterable, Identifiable {
        case full, sparse, pooled
        var id: String { rawValue }
        var prefix: String { ["full": "FB", "sparse": "FBSparse", "pooled": "FBPooled"][rawValue]! }
        var constants: String { self == .full ? "FrameBankConstants" : "\(prefix)Constants" }
        /// Only the sparse/pooled sets ship the ANE-safe encoder (Emira's GELU/LiteMLA/resize fixes).
        var encoderNeuralEngineSafe: Bool { self != .full }
    }

    /// Defaults from the Mac profile (sam_quant/video/coreml/PROFILING.md): everything on the GPU was fastest.
    /// The memory encoder gives wrong FP16 outputs on the Neural Engine, so it stays on the GPU. The image encoder
    /// does too in its stock export; the ANE-safe export (Emira's GELU + LiteMLA + resize fixes,
    /// sam_quant/video/coreml/ane_safe.py) is correct there, so `encoderUnits: .cpuAndNeuralEngine` is safe with it.
    /// `directory`: load .mlpackage files from there instead of the app bundle (for the Mac check tool).
    func load(encoderUnits: MLComputeUnits = .cpuAndGPU, memoryUnits: MLComputeUnits = .cpuAndGPU,
              decoderUnits: MLComputeUnits = .cpuAndGPU, memoryEncoderUnits: MLComputeUnits = .cpuAndGPU,
              variant: Variant = .full, directory: URL? = nil) async throws {
        let prefix = variant.prefix
        let start = CACurrentMediaTime()
        defer { loadMS = (CACurrentMediaTime() - start) * 1000 }
        func model(_ name: String, _ units: MLComputeUnits) async throws -> MLModel {
            let found: URL?
            if let directory {
                found = try await MLModel.compileModel(at: directory.appendingPathComponent("\(name).mlpackage"))
            } else {
                found = Bundle.main.url(forResource: name, withExtension: "mlmodelc")
            }
            guard let url = found else { throw FrameBankError.missingModel(name) }
            let config = MLModelConfiguration()
            config.computeUnits = units
            return try await MLModel.load(contentsOf: url, configuration: config)
        }
        encoder = try await model("\(prefix)Encoder", encoderUnits)
        encoderOnNeuralEngine = encoderUnits == .cpuAndNeuralEngine || encoderUnits == .all
        promptDecoder = try await model("\(prefix)PromptDecoder", decoderUnits)
        memoryAttention = try await model("\(prefix)MemAttention", memoryUnits)
        decoder = try await model("\(prefix)Decoder", decoderUnits)
        memoryEncoder = try await model("\(prefix)MemEncoder", memoryEncoderUnits)

        let constantsName = variant.constants
        guard let url = directory?.appendingPathComponent("\(constantsName).json")
                ?? Bundle.main.url(forResource: constantsName, withExtension: "json") else {
            throw FrameBankError.missingModel("\(constantsName).json")
        }
        let constants = try JSONDecoder().decode(Constants.self, from: Data(contentsOf: url))
        tpos = constants.maskmem_tpos_enc
        emptyMask = constants.mask_empty

        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary
        CVPixelBufferCreate(nil, Self.side, Self.side, kCVPixelFormatType_32BGRA, attributes, &buffer)
        inputBuffer = buffer
        let shape: [NSNumber] = [1, NSNumber(value: Self.rows), NSNumber(value: Self.dim)]
        memory = try MLMultiArray(shape: shape, dataType: .float32)
        memoryPos = try MLMultiArray(shape: shape, dataType: .float32)
        memoryMask = try MLMultiArray(shape: [1, NSNumber(value: Self.rows)], dataType: .float32)
    }

    private struct Constants: Decodable {
        let maskmem_tpos_enc: [[Float]]
        let mask_empty: Float
    }

    // MARK: - Tracking

    func reset() { cond = nil; recent = []; pointers = [] }

    /// First frame: `box` in frame pixels defines the object.
    func start(_ frame: CVPixelBuffer, box: CGRect) throws -> Output {
        guard let promptDecoder else { throw FrameBankError.notLoaded }
        reset()
        let (feats, size, preprocessMS, encoderMS) = try encode(frame)
        let sx = Self.promptSide / size.width, sy = Self.promptSide / size.height
        let corners = try MLMultiArray(shape: [1, 2, 2], dataType: .float32)
        for (i, v) in [box.minX * sx, box.minY * sy, box.maxX * sx, box.maxY * sy].enumerated() {
            corners[i] = NSNumber(value: Float(v))
        }

        let t0 = CACurrentMediaTime()
        let decoded = try Signposts.frames.withIntervalSignpost(Signposts.decodeName) {
            try promptDecoder.prediction(from: provider([
                "vision_feats": feats.featureValue(for: "vision_feats")!,
                "feat_s0": feats.featureValue(for: "feat_s0")!, "feat_s1": feats.featureValue(for: "feat_s1")!,
                "box": MLFeatureValue(multiArray: corners)]))
        }
        let t1 = CACurrentMediaTime()
        let written = try writeMemory(feats: feats, decoded: decoded, binarize: true)
        let t2 = CACurrentMediaTime()
        cond = (written.feats, written.pos, floats(decoded.featureValue(for: "obj_ptr")!.multiArrayValue!))
        return finish(decoded: decoded, size: size, preprocessMS: preprocessMS, encoderMS: encoderMS,
                      memoryAttentionMS: 0, decoderMS: (t1 - t0) * 1000, memoryEncoderMS: (t2 - t1) * 1000)
    }

    /// Every later frame.
    func track(_ frame: CVPixelBuffer) throws -> Output {
        guard let memoryAttention, let decoder, let memory, let memoryPos, let memoryMask else { throw FrameBankError.notLoaded }
        guard let cond else { throw FrameBankError.notStarted }
        let (feats, size, preprocessMS, encoderMS) = try encode(frame)
        fillBank(cond: cond)

        let t0 = CACurrentMediaTime()
        let attended = try Signposts.frames.withIntervalSignpost(Signposts.memoryAttentionName) {
            try memoryAttention.prediction(from: provider([
                "vision_feats": feats.featureValue(for: "vision_feats")!,
                "memory": MLFeatureValue(multiArray: memory), "memory_pos": MLFeatureValue(multiArray: memoryPos),
                "memory_mask": MLFeatureValue(multiArray: memoryMask)]))
        }
        let t1 = CACurrentMediaTime()
        let decoded = try Signposts.frames.withIntervalSignpost(Signposts.decodeName) {
            try decoder.prediction(from: provider([
                "pix_feat_with_mem": attended.featureValue(for: "pix_feat_with_mem")!,
                "feat_s0": feats.featureValue(for: "feat_s0")!, "feat_s1": feats.featureValue(for: "feat_s1")!]))
        }
        let t2 = CACurrentMediaTime()
        let written = try writeMemory(feats: feats, decoded: decoded, binarize: false)
        let t3 = CACurrentMediaTime()
        recent.append(written)
        if recent.count > Self.recentSlots { recent.removeFirst() }
        pointers.insert(floats(decoded.featureValue(for: "obj_ptr")!.multiArrayValue!), at: 0)
        if pointers.count > Self.maxPointers - 1 { pointers.removeLast() }
        return finish(decoded: decoded, size: size, preprocessMS: preprocessMS, encoderMS: encoderMS,
                      memoryAttentionMS: (t1 - t0) * 1000, decoderMS: (t2 - t1) * 1000, memoryEncoderMS: (t3 - t2) * 1000)
    }

    // MARK: - Stages

    private func encode(_ frame: CVPixelBuffer) throws -> (MLFeatureProvider, CGSize, Double, Double) {
        guard let encoder, let inputBuffer else { throw FrameBankError.notLoaded }
        let start = CACurrentMediaTime()
        let size = CGSize(width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame))
        let side = CGFloat(Self.side)
        // Squash, not letterbox: EdgeTAM and the adapters were trained on frames resized to a square.
        let squashed = CIImage(cvPixelBuffer: frame)
            .transformed(by: CGAffineTransform(scaleX: side / size.width, y: side / size.height))
        ci.render(squashed, to: inputBuffer, bounds: CGRect(x: 0, y: 0, width: side, height: side), colorSpace: nil)
        let mid = CACurrentMediaTime()
        let feats = try Signposts.frames.withIntervalSignpost(Signposts.encodeName) {
            try encoder.prediction(from: provider(["image": MLFeatureValue(pixelBuffer: inputBuffer)]))
        }
        guard encoderOnNeuralEngine else { return (feats, size, (mid - start) * 1000, (CACurrentMediaTime() - mid) * 1000) }
        // Neural Engine outputs passed straight into the GPU models give garbage masks (checked on an M1 Pro with
        // sam_quant/video/coreml/swiftcheck: mask IoU 0.015 vs 0.98 with this copy). A plain byte copy into a fresh
        // array fixes it. GPU outputs must not be copied this way (that breaks them), hence the guard.
        var own: [String: MLFeatureValue] = [:]
        for k in ["vision_feats", "feat_s0", "feat_s1"] {
            let a = feats.featureValue(for: k)!.multiArrayValue!
            let out = try MLMultiArray(shape: a.shape, dataType: a.dataType)
            let bytes = a.count * (a.dataType == .float16 ? 2 : 4)
            a.withUnsafeBytes { src in
                out.withUnsafeMutableBytes { dst, _ in dst.copyMemory(from: UnsafeRawBufferPointer(rebasing: src[0..<bytes])) }
            }
            own[k] = MLFeatureValue(multiArray: out)
        }
        return (try provider(own), size, (mid - start) * 1000, (CACurrentMediaTime() - mid) * 1000)
    }

    private func writeMemory(feats: MLFeatureProvider, decoded: MLFeatureProvider, binarize: Bool) throws
        -> (feats: [Float], pos: [Float]) {
        guard let memoryEncoder else { throw FrameBankError.notLoaded }
        let flag = try MLMultiArray(shape: [1], dataType: .float32)
        flag[0] = binarize ? 1 : 0
        let out = try Signposts.frames.withIntervalSignpost(Signposts.memoryEncodeName) {
            try memoryEncoder.prediction(from: provider([
                "vision_feats": feats.featureValue(for: "vision_feats")!,
                "low_res_mask": decoded.featureValue(for: "low_res_mask")!,
                "object_score": decoded.featureValue(for: "object_score")!,
                "binarize": MLFeatureValue(multiArray: flag)]))
        }
        return (floats(out.featureValue(for: "mem_feats")!.multiArrayValue!),
                floats(out.featureValue(for: "mem_pos")!.multiArrayValue!))
    }

    /// Lays the bank out in `memory`, `memoryPos`, `memoryMask` (see the type comment).
    private func fillBank(cond: (feats: [Float], pos: [Float], ptr: [Float])) {
        guard let memory, let memoryPos, let memoryMask else { return }
        let T = Self.tokens, D = Self.dim
        let mem = memory.dataPointer.bindMemory(to: Float.self, capacity: Self.rows * D)
        let pos = memoryPos.dataPointer.bindMemory(to: Float.self, capacity: Self.rows * D)
        let mask = memoryMask.dataPointer.bindMemory(to: Float.self, capacity: Self.rows)
        for i in 0..<Self.rows { mask[i] = emptyMask }

        func put(slot: Int, feats: [Float], posCode: [Float], age: Int) {
            let code = tpos[age]
            for r in 0..<T {
                let row = (slot * T + r) * D
                for c in 0..<D {
                    mem[row + c] = feats[r * D + c]
                    pos[row + c] = posCode[r * D + c] + code[c]
                }
                mask[slot * T + r] = 0
            }
        }
        put(slot: 0, feats: cond.feats, posCode: cond.pos, age: 6)          // prompt frame: t_pos 0 -> tpos[6]
        for (k, frame) in recent.reversed().enumerated() {                  // k = 0 is t-1
            let slot = 6 - k                                                // t-1 -> slot 6, t-6 -> slot 1
            put(slot: slot, feats: frame.feats, posCode: frame.pos, age: 6 - slot)
        }
        let base = 7 * T
        for (i, ptr) in ([cond.ptr] + pointers).enumerated() {              // 4 tokens of 64 per pointer, pos 0
            for t in 0..<4 {
                let row = (base + 4 * i + t) * D
                for c in 0..<D { mem[row + c] = ptr[t * D + c]; pos[row + c] = 0 }
                mask[base + 4 * i + t] = 0
            }
        }
    }

    private func finish(decoded: MLFeatureProvider, size: CGSize, preprocessMS: Double, encoderMS: Double,
                        memoryAttentionMS: Double, decoderMS: Double, memoryEncoderMS: Double) -> Output {
        let start = CACurrentMediaTime()
        let logits = floats(decoded.featureValue(for: "low_res_mask")!.multiArrayValue!)
        let score = floats(decoded.featureValue(for: "object_score")!.multiArrayValue!).first ?? 0
        let (image, box) = Self.render(logits: logits, side: 256, frameSize: size)
        return Output(mask: image, box: box, visible: 1 / (1 + exp(-score)), preprocessMS: preprocessMS,
                      encoderMS: encoderMS, memoryAttentionMS: memoryAttentionMS, decoderMS: decoderMS,
                      memoryEncoderMS: memoryEncoderMS, maskBoxMS: (CACurrentMediaTime() - start) * 1000)
    }

    /// The 256x256 logits cover the whole (squashed) frame: threshold at 0, tint, and box in frame pixels.
    private static func render(logits: [Float], side: Int, frameSize: CGSize) -> (CGImage?, CGRect) {
        var rgba = [UInt8](repeating: 0, count: side * side * 4)
        var minX = side, minY = side, maxX = -1, maxY = -1
        for y in 0..<side {
            for x in 0..<side where logits[y * side + x] > 0 {
                let i = (y * side + x) * 4
                rgba[i] = 0; rgba[i + 1] = 60; rgba[i + 2] = 120; rgba[i + 3] = 120   // premultiplied blue, as Segmenter
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
            }
        }
        let sx = frameSize.width / CGFloat(side), sy = frameSize.height / CGFloat(side)
        let box = maxX < 0 ? CGRect.zero : CGRect(x: CGFloat(minX) * sx, y: CGFloat(minY) * sy,
                                                  width: CGFloat(maxX - minX + 1) * sx, height: CGFloat(maxY - minY + 1) * sy)
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return (nil, box) }
        let image = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        return (image, box)
    }

    // MARK: - Helpers

    private func provider(_ values: [String: MLFeatureValue]) throws -> MLFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: values)
    }

    /// Row-major copy as Float, whatever the output dtype, honouring strides (Core ML may pad the last axis).
    private func floats(_ a: MLMultiArray) -> [Float] {
        let shape = a.shape.map(\.intValue), strides = a.strides.map(\.intValue)
        let n = a.count
        var offsets = [Int](repeating: 0, count: n)
        var index = [Int](repeating: 0, count: shape.count)
        for i in 0..<n {
            offsets[i] = zip(index, strides).reduce(0) { $0 + $1.0 * $1.1 }
            var d = shape.count - 1
            while d >= 0 { index[d] += 1; if index[d] < shape[d] { break }; index[d] = 0; d -= 1 }
        }
        switch a.dataType {
        case .float16:
            return a.withUnsafeBufferPointer(ofType: Float16.self) { p in offsets.map { Float(p[$0]) } }
        case .float32:
            return a.withUnsafeBufferPointer(ofType: Float.self) { p in offsets.map { p[$0] } }
        default:
            return (0..<n).map { a[$0].floatValue }
        }
    }
}

enum FrameBankError: LocalizedError {
    case missingModel(String)
    case notLoaded
    case notStarted

    var errorDescription: String? {
        switch self {
        case .missingModel(let name): "Frame-bank model \(name) is not in the app bundle (Models/FrameBank)."
        case .notLoaded: "Frame-bank models not loaded."
        case .notStarted: "Frame-bank tracking used before a box was drawn."
        }
    }
}
