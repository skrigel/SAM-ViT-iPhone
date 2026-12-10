import Foundation
import QuartzCore
import os

let telemetryLog = Logger(subsystem: "iPhone-SAM-ViT", category: "telemetry")

/// Every knob that defines a run. Codable so it lands verbatim in the CSV header, and
/// stamped on every row so a comparison is a `GROUP BY config_id` rather than a question
/// of what the pickers were set to twenty minutes ago.
struct RunConfig: Codable, Equatable, Hashable {
    var encoderModel = "—"
    var encoderUnits = "cpuAndGPU"
    var decoderUnits = "all"
    var stride: StrideSpec = .every(1)
    var motionSignals = MotionSignals()
    var motionParams = MotionParams()
    var controller = StrideController()
    var cameraHz: Double = 30
    /// Free-text scene label, e.g. "handheld-pan-mug". The one variable the app can't measure.
    var scene = ""

    /// Deterministic and human-readable. Swift's synthesized `hashValue` is seeded per
    /// launch, so it can't be used to join rows across runs.
    ///
    /// Carries the swept policy axes — the signal set, the loop, α, the breakpoints and which
    /// control-plane legs are live — because without them two policies land on the same
    /// `config_id` in `runs.csv` and a `GROUP BY` silently averages them together.
    ///
    /// The rule is: every knob the chosen loop *reads* has to appear, and nothing else.
    /// Omitting one collapses a sweep; stamping α onto a legacy run implies it was sensitive
    /// to something that never touched it.
    var configID: String {
        var parts = [encoderModel, encoderUnits, decoderUnits, stride.label,
                     motionSignals.label, "g\(motionParams.gain)", controller.policyLabel,
                     "up\(controller.speedUp)-dn\(controller.slowDown)"]
        // Each leg's own tuning, only when that leg is live. `policyLabel` already says
        // *which* legs are on, so this adds how hard each one pulls, not whether it exists.
        if controller.thermalEnabled {
            parts.append("tc\(controller.ceilingSerious)-\(controller.ceilingCritical)")
        }
        if controller.budgetEnabled {
            parts.append("hr\(controller.budgetHeadroomMS)")
        }
        if controller.dropsEnabled {
            parts.append("ds\(controller.dropSensitivity)")
        }
        // Only the sliding loop reads α; stamping it on a legacy run would imply a
        // sensitivity that never existed.
        if !controller.usesLegacyStep {
            parts.append("w\(controller.motionWeight)")
        }
        return (parts + ["\(Int(cameraHz))hz"]).joined(separator: "|")
    }
}

/// One CSV row. Flat on purpose — every column is a scalar an analysis script can read.
struct FrameRow: Sendable {
    var frame = 0
    var t: Double = 0               // seconds since run start
    var encoded = false
    var preprocessMS: Double = 0
    var encoderMS: Double = 0
    var decoderMS: Double = 0
    var maskBoxMS: Double = 0
    var totalMS: Double = 0
    var iou: Float = 0
    var motion: Double = 0
    var motionMS: Double = 0
    /// The reading split by source, so a fused run is attributable without rerunning.
    var motionBox: Double = 0
    var motionRotation: Double = 0
    var motionVision: Double = 0
    /// What the controller acted on: blended demand, and what thermal allowed it to do.
    var demand: Double = 0
    var thermalCeiling: Double = 1
    /// The state the ceiling reflects. Lags `device.thermal` on the way down — that gap is
    /// the ratchet working, and is worth being able to see in the CSV.
    var thermalApplied = "nominal"
    /// Encode rate the latency budget allowed, in Hz. Empty in the CSV when the leg is off.
    var budgetCeilingHz: Double = .infinity
    var dropCeiling: Double = 1
    var dropRate: Double = 0
    /// What the controller was actually clamped to after every leg. Compare against the
    /// stride spec's own ceiling to see whether a leg bound — `encodeHzTarget` cannot answer
    /// that, because it is clamped to this and so equals it exactly when a leg is working.
    var boundsUpperHz: Double = .infinity
    var encodeHzTarget: Double = 0
    var encodeHzRealized: Double = 0
    var realizedStride: Double = 0
    var dropped = 0
    var fps: Double = 0
    var device = DeviceSample()
    var error: String?
}

/// Per-run aggregates. These are the PDF's tables, computed on device.
struct RunSummary: Sendable {
    var runID = ""
    var configID = ""
    var scene = ""
    var frames = 0
    var encodes = 0
    var dropped = 0
    var durationS: Double = 0

    // Latency percentiles per stage, matching the PDF's "p50 / p90 / p99" cells.
    var encoder = Percentiles()
    var decoder = Percentiles()
    var total = Percentiles()
    var preprocessP50: Double = 0
    var maskBoxP50: Double = 0

    var meanIoU: Double = 0
    var realizedHz: Double = 0
    var realizedStride: Double = 0
    var fpsP50: Double = 0

    /// Cold start, from the PDF's cold-start table.
    var loadMS: Double = 0
    var firstPredictMS: Double = 0

    /// PDF's sustained-load measure: median of the first 10 s vs the last 10 s.
    /// A fan-cooled Mac drifted 14.4% on the GPU; a phone bends sooner.
    var driftPercent: Double = 0

    /// PDF's contention signal: current encoder latency against the fastest ever seen for
    /// this config. The policy there switches accelerator when it stays above 1.8×.
    var contentionRatio: Double = 0
    var encoderFastestMS: Double = 0

    var thermalAtStart = "nominal"
    var thermalAtEnd = "nominal"
    var meanCPUPercent: Double = 0

    /// Mean blended demand. The policy's own account of how hard it thought it was working,
    /// against `realizedStride` as what it actually did.
    var meanDemand: Double = 0
    /// Fraction of frames *any* control-plane leg held the rate below what the stride spec
    /// allowed. Zero here means a run with legs enabled never actually exercised them — which
    /// otherwise reads as a null result rather than an untested condition.
    var throttledFraction: Double = 0

    struct Percentiles: Sendable {
        var p50: Double = 0
        var p90: Double = 0
        var p99: Double = 0
    }
}

/// Writes per-frame CSV to Documents and appends a one-line summary per run.
///
/// Two files by design:
///   `frames-<runID>.csv` — every frame of one run, config stamped on each row.
///   `runs.csv`           — one row per run, appended across launches. This is the table
///                          you actually plot: quality against realized encode rate.
///
/// All disk work happens on a utility queue. `record` is called from the main actor at
/// frame rate, so it must not block.
final class TelemetryLog: @unchecked Sendable {

    static let shared = TelemetryLog()

    private let queue = DispatchQueue(label: "telemetry.writer", qos: .utility)
    private let lock = NSLock()

    private var handle: FileHandle?
    private var config = RunConfig()
    private var runID = ""
    private var startedAt: CFTimeInterval = 0
    private var rows: [FrameRow] = []       // retained for the summary; ~1800 rows per minute
    private var frameCount = 0
    private var pending: [String] = []
    /// Open Points-of-Interest interval for the current run, so an Instruments trace can be
    /// range-selected to exactly this run. Paired with `runID` in the signpost message.
    private var runInterval: OSSignpostIntervalState?

    private(set) var isRecording = false
    private(set) var currentURL: URL?

    static var directory: URL {
        let base = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("telemetry", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    // MARK: - Lifecycle

    @discardableResult
    func start(config: RunConfig) -> URL? {
        stop()   // never leave a run half-open

        let stamp = Self.stampFormatter.string(from: Date())
        let id = "\(stamp)-\(config.stride.label.replacingOccurrences(of: " ", with: ""))-\(config.motionSignals.label)"
        let url = Self.directory.appendingPathComponent("frames-\(id).csv")

        lock.withLock {
            self.config = config
            self.runID = id
            self.startedAt = CACurrentMediaTime()
            self.rows = []
            self.frameCount = 0
            self.pending = []
            self.isRecording = true
            self.currentURL = url
            // Both IDs go in the message so the trace is self-describing: a range selection
            // in Instruments names the CSV it belongs to without any cross-referencing.
            self.runInterval = Signposts.runs.beginInterval(
                Signposts.runName,
                id: Signposts.runs.makeSignpostID(),
                "\(id, privacy: .public) \(config.configID, privacy: .public)"
            )
        }

        queue.async {
            FileManager.default.createFile(atPath: url.path, contents: nil)
            self.handle = try? FileHandle(forWritingTo: url)
            // `#` comment lines carry the full config verbatim; pandas skips them with
            // `comment='#'`, and nothing about the run has to be reconstructed by hand.
            var preamble = "# runID,\(id)\n# configID,\(config.configID)\n"
            if let json = try? JSONEncoder().encode(config),
               let text = String(data: json, encoding: .utf8) {
                preamble += "# config,\(Self.escape(text))\n"
            }
            self.write(preamble + Self.header + "\n")
        }
        telemetryLog.info("telemetry start \(id, privacy: .public)")
        return url
    }

    func record(_ row: FrameRow) {
        guard isRecording else { return }
        let line = Self.line(row, runID: runID, config: config)
        lock.withLock {
            rows.append(row)
            pending.append(line)
        }
        queue.async { self.flushPending() }
    }

    /// Closes the run, appends its summary to `runs.csv`, returns the summary.
    @discardableResult
    func stop(loadMS: Double = 0, firstPredictMS: Double = 0) -> RunSummary? {
        guard isRecording else { return nil }

        let (capturedRows, id, cfg, started, interval) = lock.withLock {
            isRecording = false
            defer { runInterval = nil }
            return (rows, runID, config, startedAt, runInterval)
        }
        // Closed on every path, including the empty-run one below: an interval left open
        // runs to the end of the trace and silently swallows every later run's power data.
        if let interval {
            Signposts.runs.endInterval(Signposts.runName, interval,
                                       "frames \(capturedRows.count, privacy: .public)")
        }
        guard !capturedRows.isEmpty else {
            queue.async { self.closeHandle() }
            return nil
        }

        var summary = Self.summarize(capturedRows, runID: id, config: cfg, started: started)
        summary.loadMS = loadMS
        summary.firstPredictMS = firstPredictMS

        queue.async {
            self.flushPending()
            self.closeHandle()
            self.appendSummary(summary, config: cfg)
        }
        telemetryLog.info("telemetry stop \(id, privacy: .public) frames=\(summary.frames)")
        return summary
    }

    // MARK: - Writing

    private func flushPending() {
        let lines = lock.withLock { () -> [String] in
            defer { pending.removeAll(keepingCapacity: true) }
            return pending
        }
        guard !lines.isEmpty else { return }
        write(lines.joined(separator: "\n") + "\n")
    }

    private func write(_ text: String) {
        guard let handle, let data = text.data(using: .utf8) else { return }
        try? handle.write(contentsOf: data)
    }

    private func closeHandle() {
        try? handle?.close()
        handle = nil
    }

    private func appendSummary(_ s: RunSummary, config: RunConfig) {
        let url = Self.directory.appendingPathComponent("runs.csv")
        let exists = FileManager.default.fileExists(atPath: url.path)
        var text = exists ? "" : Self.summaryHeader + "\n"
        text += Self.summaryLine(s, config: config) + "\n"

        guard let data = text.data(using: .utf8) else { return }
        if exists, let handle = try? FileHandle(forWritingTo: url) {
            try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
            try? handle.close()
        } else {
            try? data.write(to: url)
        }
    }

    // MARK: - Aggregation

    static func summarize(_ rows: [FrameRow], runID: String,
                          config: RunConfig, started: CFTimeInterval) -> RunSummary {
        var s = RunSummary()
        s.runID = runID
        s.configID = config.configID
        s.scene = config.scene
        s.frames = rows.count
        s.dropped = rows.last?.dropped ?? 0
        s.durationS = (rows.last?.t ?? 0) - (rows.first?.t ?? 0)

        let encodeRows = rows.filter(\.encoded)
        s.encodes = encodeRows.count

        let encoderTimes = encodeRows.map(\.encoderMS)
        s.encoder = percentiles(encoderTimes)
        s.decoder = percentiles(rows.map(\.decoderMS))
        s.total = percentiles(rows.map(\.totalMS))
        s.preprocessP50 = percentiles(encodeRows.map(\.preprocessMS)).p50
        s.maskBoxP50 = percentiles(rows.map(\.maskBoxMS)).p50
        s.fpsP50 = percentiles(rows.map(\.fps)).p50

        s.meanIoU = rows.isEmpty ? 0 : rows.reduce(0.0) { $0 + Double($1.iou) } / Double(rows.count)
        s.realizedHz = s.durationS > 0 ? Double(s.encodes) / s.durationS : 0
        s.realizedStride = s.realizedHz > 0 ? config.cameraHz / s.realizedHz : 0

        // Contention: p50 against the fastest encode ever observed in this run. On a quiet
        // device this sits near 1.0; sustained >1.8× is the PDF's switch threshold.
        s.encoderFastestMS = encoderTimes.min() ?? 0
        s.contentionRatio = s.encoderFastestMS > 0 ? s.encoder.p50 / s.encoderFastestMS : 0

        // Drift: first 10 s vs last 10 s of encoder latency.
        if let firstT = rows.first?.t, let lastT = rows.last?.t, lastT - firstT > 25 {
            let head = encodeRows.filter { $0.t <= firstT + 10 }.map(\.encoderMS)
            let tail = encodeRows.filter { $0.t >= lastT - 10 }.map(\.encoderMS)
            let a = percentiles(head).p50
            let b = percentiles(tail).p50
            if a > 0 { s.driftPercent = (b - a) / a * 100 }
        }

        s.thermalAtStart = rows.first?.device.thermalLabel ?? "nominal"
        s.thermalAtEnd = rows.last?.device.thermalLabel ?? "nominal"
        let cpu = rows.map(\.device.cpuPercent).filter { $0 > 0 }
        s.meanCPUPercent = cpu.isEmpty ? 0 : cpu.reduce(0, +) / Double(cpu.count)

        s.meanDemand = rows.isEmpty ? 0 : rows.reduce(0.0) { $0 + $1.demand } / Double(rows.count)
        // A leg binds when it holds the ceiling below what the stride spec alone would have
        // allowed — one comparison covering all three, since `boundsUpperHz` is already the
        // most restrictive of them.
        //
        // The obvious formulations are both wrong. Against `encodeHzTarget`: the target is
        // clamped to this ceiling, so they are equal exactly when a leg is working, and the
        // test never fires. Against `dropCeiling < 1`: that is true for any nonzero drop rate,
        // including rates far too small to move the rate off its bound.
        let specUpper = config.stride.hzBounds(cameraHz: config.cameraHz).upperBound
        let throttled = rows.filter { $0.boundsUpperHz < specUpper - 1e-6 }.count
        s.throttledFraction = rows.isEmpty ? 0 : Double(throttled) / Double(rows.count)
        return s
    }

    /// Nearest-rank percentiles. Exact for the sample, no interpolation — matches how the
    /// PDF's p50/p90/p99 cells were taken.
    static func percentiles(_ values: [Double]) -> RunSummary.Percentiles {
        let sorted = values.filter { $0 > 0 }.sorted()
        guard !sorted.isEmpty else { return RunSummary.Percentiles() }
        func pick(_ q: Double) -> Double {
            let index = Int((q * Double(sorted.count)).rounded(.up)) - 1
            return sorted[min(max(index, 0), sorted.count - 1)]
        }
        return .init(p50: pick(0.50), p90: pick(0.90), p99: pick(0.99))
    }

    // MARK: - CSV formatting

    static let header = [
        "run_id", "config_id", "scene", "frame", "t_s", "encoded",
        "preprocess_ms", "encoder_ms", "decoder_ms", "maskbox_ms", "total_ms",
        "iou", "motion", "motion_ms", "motion_box", "motion_rot", "motion_vision",
        "demand", "thermal_ceiling", "thermal_applied",
        "budget_ceiling_hz", "drop_ceiling", "drop_rate", "bounds_upper_hz",
        "encode_hz_target", "encode_hz_realized", "realized_stride",
        "dropped", "fps",
        "thermal", "low_power", "mem_mb", "cpu_pct",
        "stride", "motion_source", "policy", "motion_weight", "encoder_model", "encoder_units", "decoder_units",
        "camera_hz", "error"
    ].joined(separator: ",")

    static let summaryHeader = [
        "run_id", "config_id", "scene", "frames", "encodes", "dropped", "duration_s",
        "encoder_p50", "encoder_p90", "encoder_p99",
        "decoder_p50", "decoder_p90", "decoder_p99",
        "total_p50", "total_p90", "total_p99",
        "preprocess_p50", "maskbox_p50",
        "mean_iou", "realized_hz", "realized_stride", "fps_p50",
        "load_ms", "first_predict_ms", "drift_pct",
        "contention_ratio", "encoder_fastest_ms",
        "thermal_start", "thermal_end", "mean_cpu_pct",
        "mean_demand", "throttled_frac",
        "stride", "motion_source", "policy", "motion_weight", "thermal_enabled",
        "encoder_model", "encoder_units", "decoder_units", "camera_hz"
    ].joined(separator: ",")

    private static func line(_ r: FrameRow, runID: String, config: RunConfig) -> String {
        [
            runID, config.configID, escape(config.scene), "\(r.frame)", f(r.t, 4), r.encoded ? "1" : "0",
            f(r.preprocessMS), f(r.encoderMS), f(r.decoderMS), f(r.maskBoxMS), f(r.totalMS),
            f(Double(r.iou), 4), f(r.motion, 5), f(r.motionMS),
            f(r.motionBox, 5), f(r.motionRotation, 5), f(r.motionVision, 5),
            f(r.demand, 4), f(r.thermalCeiling, 3), r.thermalApplied,
            r.budgetCeilingHz.isFinite ? f(r.budgetCeilingHz, 2) : "",
            f(r.dropCeiling, 3), f(r.dropRate, 4),
            r.boundsUpperHz.isFinite ? f(r.boundsUpperHz, 2) : "",
            f(r.encodeHzTarget), f(r.encodeHzRealized), f(r.realizedStride, 3),
            "\(r.dropped)", f(r.fps),
            r.device.thermalLabel, r.device.lowPowerMode ? "1" : "0",
            f(r.device.availableMemoryMB, 1), f(r.device.cpuPercent, 1),
            config.stride.label, config.motionSignals.label, config.controller.policyLabel,
            f(config.controller.motionWeight, 2),
            escape(config.encoderModel), config.encoderUnits, config.decoderUnits,
            f(config.cameraHz, 1), escape(r.error ?? "")
        ].joined(separator: ",")
    }

    private static func summaryLine(_ s: RunSummary, config: RunConfig) -> String {
        [
            s.runID, s.configID, escape(s.scene), "\(s.frames)", "\(s.encodes)", "\(s.dropped)",
            f(s.durationS, 2),
            f(s.encoder.p50), f(s.encoder.p90), f(s.encoder.p99),
            f(s.decoder.p50), f(s.decoder.p90), f(s.decoder.p99),
            f(s.total.p50), f(s.total.p90), f(s.total.p99),
            f(s.preprocessP50), f(s.maskBoxP50),
            f(s.meanIoU, 4), f(s.realizedHz), f(s.realizedStride, 3), f(s.fpsP50),
            f(s.loadMS), f(s.firstPredictMS), f(s.driftPercent, 2),
            f(s.contentionRatio, 3), f(s.encoderFastestMS),
            s.thermalAtStart, s.thermalAtEnd, f(s.meanCPUPercent, 1),
            f(s.meanDemand, 4), f(s.throttledFraction, 4),
            config.stride.label, config.motionSignals.label, config.controller.policyLabel,
            f(config.controller.motionWeight, 2),
            config.controller.thermalEnabled ? "1" : "0",
            escape(config.encoderModel), config.encoderUnits, config.decoderUnits,
            f(config.cameraHz, 1)
        ].joined(separator: ",")
    }

    private static func f(_ value: Double, _ places: Int = 3) -> String {
        value.isFinite ? String(format: "%.\(places)f", value) : "0"
    }

    private static func escape(_ text: String) -> String {
        guard text.contains(",") || text.contains("\"") || text.contains("\n") else { return text }
        return "\"" + text.replacingOccurrences(of: "\"", with: "\"\"")
            .replacingOccurrences(of: "\n", with: " ") + "\""
    }

    private static let stampFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter
    }()
}
