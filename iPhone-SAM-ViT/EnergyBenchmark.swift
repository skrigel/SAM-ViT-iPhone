import CoreML
import CoreVideo
import Foundation
import QuartzCore
import os

/// Energy per encoder pass, GPU vs Neural Engine (plot 2: energy per inference vs segmentation accuracy).
///
/// iOS gives an app no reading of its own power, so the energy comes from a Power Profiler trace recorded while this
/// runs. Power Profiler's system lane is in absolute units, but it is the whole phone, so the benchmark alternates:
///
///   idle 30 s → encoder A flat out 60 s → idle 30 s → encoder B flat out 60 s → idle 30 s → …
///
/// and the analysis takes, per run segment, (mean system power − mean power of the idle segments either side) ×
/// duration ÷ passes = energy per encoder pass. With "reverse round" on, the sequence then repeats in reverse order,
/// so a variant that happens to run later (warmer phone) is not favoured.
///
/// Only the encoder runs: the model is called directly on the bundled 512×512 test images, with no letterbox (Core
/// Image would add GPU work to every variant) and no decoder. Every segment is a Points of Interest interval (`idle`
/// or `encoder`, message = variant label) for cutting up the trace, and is also written to
/// `Documents/energy_benchmark-<stamp>.csv` with wall-clock times, pass counts and latencies.
///
/// Variant labels match EncoderCheck's, so energy here joins with accuracy there.
enum EnergyBenchmark {

    /// GPU, Neural Engine, corrected Neural Engine (the plan's three points), plus the corrected model on the GPU.
    static let variantLabels = ["Stock, GPU", "Stock, Neural Engine", "ANE-safe, Neural Engine", "ANE-safe, GPU"]
    static var variants: [EncoderCheck.Variant] {
        variantLabels.compactMap { label in EncoderCheck.variants.first { $0.label == label } }
    }

    struct Settings: Sendable {
        var idleSeconds: Double = 30
        var runSeconds: Double = 60
        var reverseRound = true

        var totalSeconds: Double {
            let n = Double(EnergyBenchmark.variantLabels.count)
            return Double(reverseRound ? 2 : 1) * (idleSeconds + n * (runSeconds + idleSeconds))
        }
    }

    struct Segment: Sendable {
        let round: Int
        let kind: String            // "idle" or "encoder"
        let variant: String         // "" for idle
        let units: String
        let start: Date
        let end: Date
        let passes: Int
        let meanMS: Double
        let p50MS: Double
        let thermalStart: String
        let thermalEnd: String
    }

    private static let signposts = OSSignposter(subsystem: Signposts.subsystem, category: .pointsOfInterest)

    /// Runs the whole sequence; returns the CSV. Call off the main thread. Cancelling the task stops it after the
    /// current pass and still writes the segments finished so far.
    static func run(
        settings: Settings = Settings(),
        outputDirectory: URL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0],
        locate: (String, String) -> URL? = { Bundle.main.url(forResource: $0, withExtension: $1) },
        progress: @Sendable (String) -> Void = { _ in }
    ) async throws -> URL {
        // Test images: the encoder check's, already 512×512.
        progress("Loading test images…")
        var images: [CVPixelBuffer] = []
        for k in 0..<100 {
            guard let url = locate(String(format: "encoder_check_%02d", k), "pngdata") else { break }
            images.append(try EncoderCheck.pixelBuffer(png: url))
        }
        guard !images.isEmpty else { throw EncoderCheck.CheckError.missing("encoder_check_00.pngdata") }

        // Load and warm every model first, so the idle segments are really idle (the first Neural Engine load
        // compiles, which takes seconds of CPU).
        var models: [(EncoderCheck.Variant, SAMImageEncoder)] = []
        for (k, v) in variants.enumerated() {
            progress("Loading \(k + 1)/\(variants.count): \(v.label)…")
            guard let url = locate(v.model, "mlmodelc") else { throw EncoderCheck.CheckError.missing(v.model) }
            let config = MLModelConfiguration()
            config.computeUnits = v.units
            let model = try SAMImageEncoder(contentsOf: url, configuration: config)
            for i in 0..<3 { _ = try await model.prediction(input: SAMImageEncoderInput(image: images[i % images.count])) }
            models.append((v, model))
        }

        let stamp = EncoderCheck.stampFormatter.string(from: Date())
        let csvURL = outputDirectory.appendingPathComponent("energy_benchmark-\(stamp).csv")
        var segments: [Segment] = []
        defer { try? write(segments, to: csvURL) }

        let rounds = settings.reverseRound ? [models, Array(models.reversed())] : [models]
        do {
            for (r, order) in rounds.enumerated() {
                segments.append(try await idle(round: r + 1, seconds: settings.idleSeconds, progress: progress))
                for (v, model) in order {
                    segments.append(try encode(round: r + 1, variant: v, model: model, images: images,
                                               seconds: settings.runSeconds, progress: progress))
                    segments.append(try await idle(round: r + 1, seconds: settings.idleSeconds, progress: progress))
                }
            }
        } catch is CancellationError {
            progress("Stopped")
        }
        return csvURL
    }

    private static func idle(round: Int, seconds: Double, progress: (String) -> Void) async throws -> Segment {
        progress("Round \(round): idle \(Int(seconds)) s (baseline)")
        let thermal = EncoderCheck.thermalLabel()
        let start = Date()
        let state = signposts.beginInterval("idle", "round \(round)")
        defer { signposts.endInterval("idle", state) }
        try await Task.sleep(for: .seconds(seconds))
        return Segment(round: round, kind: "idle", variant: "", units: "", start: start, end: Date(), passes: 0,
                       meanMS: .nan, p50MS: .nan, thermalStart: thermal, thermalEnd: EncoderCheck.thermalLabel())
    }

    private static func encode(round: Int, variant: EncoderCheck.Variant, model: SAMImageEncoder,
                               images: [CVPixelBuffer], seconds: Double,
                               progress: (String) -> Void) throws -> Segment {
        progress("Round \(round): \(variant.label), \(Int(seconds)) s")
        let thermal = EncoderCheck.thermalLabel()
        let start = Date()
        let state = signposts.beginInterval("encoder", "\(variant.label, privacy: .public)")
        defer { signposts.endInterval("encoder", state) }
        let end = CACurrentMediaTime() + seconds
        var times: [Double] = []
        var i = 0
        while CACurrentMediaTime() < end {
            if Task.isCancelled { throw CancellationError() }
            let t = CACurrentMediaTime()
            _ = try model.prediction(input: SAMImageEncoderInput(image: images[i % images.count]))
            times.append((CACurrentMediaTime() - t) * 1000)
            i += 1
        }
        let sorted = times.sorted()
        return Segment(round: round, kind: "encoder", variant: variant.label, units: variant.unitsName,
                       start: start, end: Date(), passes: times.count,
                       meanMS: times.reduce(0, +) / Double(max(times.count, 1)),
                       p50MS: sorted.isEmpty ? .nan : sorted[sorted.count / 2],
                       thermalStart: thermal, thermalEnd: EncoderCheck.thermalLabel())
    }

    private static func write(_ segments: [Segment], to url: URL) throws {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let f = { (x: Double) in x.isNaN ? "" : String(format: "%.3f", x) }
        var lines = ["device,round,kind,variant,units,start,end,seconds,passes,mean_ms,p50_ms,thermal_start,thermal_end"]
        let device = EncoderCheck.csv(EncoderCheck.deviceModel())
        for s in segments {
            lines.append([device, "\(s.round)", s.kind, EncoderCheck.csv(s.variant), s.units,
                          iso.string(from: s.start), iso.string(from: s.end), f(s.end.timeIntervalSince(s.start)),
                          "\(s.passes)", f(s.meanMS), f(s.p50MS), s.thermalStart, s.thermalEnd].joined(separator: ","))
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }
}
