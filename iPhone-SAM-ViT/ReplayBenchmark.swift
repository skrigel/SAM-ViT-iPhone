import Foundation
import QuartzCore

nonisolated final class ReplayControl: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    func cancel() { lock.withLock { cancelled = true } }
    func check() throws {
        if lock.withLock({ cancelled }) { throw CancellationError() }
    }
}


nonisolated enum ReplayExperiment: String, CaseIterable, Sendable {
    case rotaryCache = "rotary-cache"
    case inputBuffer = "input-buffer"
    case resize, copy
    var label: String {
        switch self {
        case .rotaryCache: return "Attention input reuse"
        case .inputBuffer: return "Input buffer"
        case .resize: return "Image resize"
        case .copy: return "Tensor copy"
        }
    }
}

enum ReplayBenchmark {
    nonisolated static func run(control: ReplayControl, experiment: ReplayExperiment = .inputBuffer, fixtureDirectory: URL? = nil, modelDirectory: URL? = nil, outputDirectory: URL? = nil, progress: @escaping @Sendable (String) -> Void) throws -> URL {
        try control.check()
        let frames = try (0..<18).map { index -> [UInt8] in
            let name = String(format: "rgb_%03d", index)
            let url = fixtureDirectory?.appendingPathComponent(name + ".bin")
                ?? Bundle.main.url(forResource: name, withExtension: "bin", subdirectory: "ReplayFixtures")
                ?? Bundle.main.url(forResource: name, withExtension: "bin")
            guard let url else { throw FrameBankError.missingResource(name) }
            let bytes = [UInt8](try Data(contentsOf: url))
            guard bytes.count == 1280 * 720 * 3 else { throw FrameBankError.invalidTensor(name) }
            return bytes
        }
        let tracker = try FrameBankTracker(directory: modelDirectory ?? FrameBankTracker.bundledDirectory(), accelerated: true)
        let box: [Float] = [380 * 1024 / 1280, 355 * 1024 / 720, 890 * 1024 / 1280, 665 * 1024 / 720]
        let framesPerPass = experiment == .rotaryCache ? frames.count * 3 : frames.count
        var records: [[String: Any]] = []
        var referenceMasks: [[UInt8]] = []
        for pass in -1..<4 {
            try control.check()
            tracker.reset()
            let candidate = pass == 1 || pass == 2
            tracker.fastTensorCopies = experiment == .copy ? candidate : true
            tracker.reuseRotaryInputs = experiment == .rotaryCache && candidate
            let name = pass < 0 ? "warmup" : (candidate ? "B-fast" : "A-original")
            for index in 0..<framesPerPass {
                let sourceIndex = index % frames.count
                try control.check()
                guard !ProcessInfo.processInfo.isLowPowerModeEnabled else {
                    throw NSError(domain: "Replay", code: 1, userInfo: [NSLocalizedDescriptionKey: "Low Power Mode changed during replay. Restart with it off."])
                }
                guard ProcessInfo.processInfo.thermalState.rawValue < ProcessInfo.ThermalState.serious.rawValue else {
                    throw NSError(domain: "Replay", code: 2, userInfo: [NSLocalizedDescriptionKey: "Phone became too warm. Let it cool before restarting."])
                }
                let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
                let measured = try autoreleasepool { () -> (FrameBankTracker.Output, [UInt8], Double, Double) in
                    let start = CACurrentMediaTime()
                    let input = try FrameBankImage.normalizedRGB(frames[sourceIndex], width: 1280, height: 720, optimizedResize: experiment == .rotaryCache || experiment == .inputBuffer || (experiment == .resize && candidate), directInput: experiment == .rotaryCache || (experiment == .inputBuffer && candidate))
                    let prepared = CACurrentMediaTime()
                    let output = try tracker.process(image: input, box: box)
                    let mask = FrameBankImage.binaryMask(output.logits, width: 1280, height: 720)
                    return (output, mask, (prepared-start)*1000, (CACurrentMediaTime()-start)*1000)
                }
                if pass >= 0 {
                    if pass == 0 { referenceMasks.append(measured.1) }
                    let expected = referenceMasks[index]
                    var intersection = 0, union = 0, different = 0
                    for i in expected.indices {
                        if expected[i] != measured.1[i] { different += 1 }
                        if expected[i] != 0 && measured.1[i] != 0 { intersection += 1 }
                        if expected[i] != 0 || measured.1[i] != 0 { union += 1 }
                    }
                    records.append([
                        "pass": pass, "variant": name, "frame": index, "source_frame": sourceIndex, "foreground_pixels": measured.1.filter { $0 != 0 }.count,
                        "preprocess_ms": measured.2, "total_ms": measured.3,
                        "encoder_ms": measured.0.encoderMS, "attention_ms": measured.0.attentionMS,
                        "decoder_ms": measured.0.decoderMS, "memory_ms": measured.0.memoryMS,
                        "mask_different_pixels": different, "mask_iou": union == 0 ? 1.0 : Double(intersection) / Double(union),
                        "thermal_start": thermalStart, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                        "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled
                    ])
                }
                progress("\(pass < 0 ? "Warm-up" : "Pass \(pass + 1)/4 · \(name)"): frame \(index + 1)/\(framesPerPass)")
            }
        }
        try control.check()
        let directory = outputDirectory ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("replay", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("\(experiment.rawValue)-replay-\(UUID().uuidString).json")
        let report: [String: Any] = [
            "test": "\(experiment.rawValue) ABBA", "frames_per_pass": framesPerPass, "clip_cycles": framesPerPass / frames.count, "warmup_passes": 1,
            "compute": "encoder/attention cpuAndGPU; other stages cpuOnly",
            "timing_scope": "preprocess + inference + binary mask; excludes loading, mask comparison, and UI",
            "created_at": ISO8601DateFormatter().string(from: Date()), "records": records
        ]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
        return url
    }
}
