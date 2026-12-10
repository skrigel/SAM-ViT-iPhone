import Foundation
import QuartzCore

/// How often the encoder runs.
///
/// Parameterized in *camera-frame strides* because that's the legible comparison axis
/// (1 vs 2 vs 4), but converted to Hz at runtime because Hz is the physical quantity
/// energy bills against. `.every(2)` is 15 Hz at 30 fps and 7.5 Hz at 15 fps — so when
/// the camera rate is also swept, group results by Hz, not by stride.
enum StrideSpec: Hashable, Codable, CaseIterable {
    /// Encode every Nth camera frame. The fixed sweep: 1, 2, 4.
    case every(Int)
    /// Controller roams between two strides. Bounds are strides so an adaptive run's
    /// realized average (e.g. 2.7×) lands on the same axis as the fixed points.
    case adaptive(fastest: Int, slowest: Int)

    static var allCases: [StrideSpec] {
        [.every(1), .every(2), .every(4), .adaptive(fastest: 1, slowest: 4)]
    }

    /// Hz the clock starts at. Adaptive starts fast and lets the controller back off.
    func initialHz(cameraHz: Double) -> Double {
        switch self {
        case .every(let n):          cameraHz / Double(max(1, n))
        case .adaptive(let fast, _): cameraHz / Double(max(1, fast))
        }
    }

    /// Clamp range for the controller. `.every` collapses to a single point, which is
    /// what makes fixed mode the degenerate case of adaptive rather than a separate path.
    func hzBounds(cameraHz: Double) -> ClosedRange<Double> {
        switch self {
        case .every(let n):
            let hz = cameraHz / Double(max(1, n))
            return hz...hz
        case .adaptive(let fast, let slow):
            let lo = cameraHz / Double(max(1, max(fast, slow)))
            let hi = cameraHz / Double(max(1, min(fast, slow)))
            return lo...max(lo, hi)
        }
    }

    var label: String {
        switch self {
        case .every(let n):             "stride \(n)"
        case .adaptive(let f, let s):   "adaptive \(f)–\(s)"
        }
    }
}

/// Decides, per camera frame, whether the encoder runs.
///
/// Deadline-based rather than a frame counter: the delivered frame rate is a *dependent*
/// variable here (`CameraSource` drops frames that arrive while the tracker is busy), so
/// counting delivered frames would mean striding on something the experiment doesn't control.
/// A deadline degrades to a rate target instead of silently changing meaning.
///
/// Not thread-safe by design — only ever touched on the camera frame queue.
struct EncodeClock {

    /// Configured (nominal) camera rate. Sets the jitter tolerance and the stride↔Hz conversion.
    var cameraHz: Double = 30

    private(set) var targetHz: Double = 30
    private var scheduled: CFTimeInterval = 0
    /// Optional rather than a 0 sentinel: 0 is a legitimate timestamp on any clock whose
    /// origin is the run, and conflating it with "never encoded" silently disables the
    /// deadline pull-in below on the first interval.
    private var lastEncode: CFTimeInterval?
    private var recent: [CFTimeInterval] = []   // encode timestamps, trailing window

    /// Window used for the realized-rate readout.
    private let window: CFTimeInterval = 2.0

    mutating func setTarget(hz: Double) {
        let previous = targetHz
        targetHz = max(0.1, hz)

        // Speeding up has to move the *pending* deadline, not just the one after it. Without
        // this the controller's reaction waits out a period sized by the old, slower rate —
        // up to four camera frames under `adaptive 1–4` — which is precisely the lag a
        // predictive signal exists to remove, so the IMU and Vision legs would be evaluated
        // with their whole mechanism disabled.
        //
        // Asymmetric on purpose: slowing down leaves the deadline alone. The frame the clock
        // already committed to still encodes, and the longer period applies from there — a
        // decaying rate must not be able to defer work indefinitely.
        guard targetHz > previous, let lastEncode else { return }
        scheduled = min(scheduled, lastEncode + 1 / targetHz)
    }

    /// A frame arriving just shy of the deadline still counts. Without this, camera jitter
    /// makes a 66.67 ms deadline miss at 66.5 ms and encode at 99.9 ms instead — you ask for
    /// 15 Hz and measure 10.
    private var tolerance: CFTimeInterval { 0.4 / max(cameraHz, 1) }

    mutating func shouldEncode(now: CFTimeInterval, force: Bool) -> Bool {
        let period = 1 / targetHz

        if force {
            scheduled = now + period
            record(now)
            return true
        }

        guard now >= scheduled - tolerance else { return false }

        // Advance from the grid, not from `now`, so stride 2 stays phase-locked to every
        // other frame instead of slowly sliding to every third.
        scheduled += period
        // ...but resync after a stall rather than burst-encoding to catch up.
        if scheduled <= now { scheduled = now + period }

        record(now)
        return true
    }

    private mutating func record(_ t: CFTimeInterval) {
        lastEncode = t
        recent.append(t)
        while let first = recent.first, t - first > window { recent.removeFirst() }
    }

    /// Encodes per second actually achieved. Diverges from `targetHz` when thermally
    /// limited or when encode latency exceeds the period — that gap is itself a result.
    var realizedHz: Double {
        guard let first = recent.first, let last = recent.last, recent.count > 1, last > first else {
            return 0
        }
        return Double(recent.count - 1) / (last - first)
    }

    /// Realized rate expressed back on the stride axis, so an adaptive run is comparable
    /// to the fixed points it falls between.
    var realizedStride: Double {
        realizedHz > 0 ? cameraHz / realizedHz : 0
    }

    mutating func reset() {
        scheduled = 0
        lastEncode = nil
        recent.removeAll()
    }
}

/// Minimal adaptive controller. Runs continuous Hz internally (never snapped to the integer
/// grid — the whole point of adaptive is landing *between* the fixed points) and only clamps
/// to the spec's bounds. For `.every`, the bounds collapse so this is a no-op by construction.
///
/// The rate walks multiplicatively toward a bound: evidence that the cached embedding is going
/// stale speeds it up, the absence of such evidence lets it decay. See `legacyNext`.
struct StrideController: Codable, Hashable {

    /// How the rate walks. Independent of which signals feed it, so the loop shape and the
    /// control-plane legs below can be swept against each other.
    enum Loop: String, Codable, CaseIterable, Hashable {
        /// Binary thresholds, stepped at both call sites. The published rule — see `legacyNext`.
        case legacy
        /// Sliding demand blended by `motionWeight`, one step per frame. See `next`.
        case sliding

        var label: String { rawValue }
    }

    /// Defaults to `.legacy`, so an unconfigured run reproduces the poster rather than
    /// silently measuring the new rule.
    var loop: Loop = .legacy

    // MARK: Control-plane legs
    //
    // The poster's diagram has three device inputs. Each is an independent toggle rather than
    // a rung on a fixed ladder, so any subset can be swept — the cumulative ladder
    // (none → +thermal → +budget → +drops) is just one path through the 2³ grid, and a
    // one-at-a-time ablation is another.
    //
    // All three are **ceilings on the bounds**, never terms in the loop. They answer "how much
    // work is affordable", while motion and IoU answer "how much is needed". Keeping them on
    // opposite sides of the clamp is what lets a device signal only ever reduce work.

    /// Thermal state · low-power mode.
    var thermalEnabled = false
    /// Encode latency against the frame budget.
    var budgetEnabled = false
    /// Frames the camera dropped because the pipeline was busy.
    var dropsEnabled = false

    /// Identifies the combination for the CSV, e.g. `legacy`, `legacy+thermal+budget`.
    var policyLabel: String {
        var parts = [loop.label]
        if thermalEnabled { parts.append("thermal") }
        if budgetEnabled { parts.append("budget") }
        if dropsEnabled { parts.append("drops") }
        return parts.joined(separator: "+")
    }

    /// Whether anything reads `DeviceMonitor` or the pipeline's own timings.
    var usesDeviceState: Bool { thermalEnabled || budgetEnabled || dropsEnabled }
    /// Whether the rate walks by the original binary rule.
    var usesLegacyStep: Bool { loop == .legacy }

    // MARK: Legacy rule

    /// Predicted IoU below which a stale embedding is assumed to be hurting. `.legacy` only.
    var iouFloor: Float = 0.6
    /// Fraction of the box diagonal per frame above which motion is "fast". `.legacy` only.
    var motionFloor: Double = 0.03

    /// The original rule, verbatim, called once before the gate with motion and once after
    /// the decoder with IoU.
    ///
    /// Two frame-rate dependencies are preserved **on purpose**:
    ///   - the step is per *call*, so it compounds twice per frame;
    ///   - `speedUp` / `slowDown` are per frame, so they mean different things at 15, 30
    ///     and 60 fps.
    ///
    /// Both are defects, and both are what the published numbers were measured with. Fixing
    /// them would retroactively invalidate the poster, so they stay.
    func legacyNext(hz: Double, bounds: ClosedRange<Double>,
                    iou: Float?, motion: Double?, plausible: Bool) -> Double {
        guard bounds.lowerBound < bounds.upperBound else { return bounds.lowerBound }

        let proposed: Double
        if !plausible {
            proposed = bounds.upperBound
        } else if (iou.map { $0 < iouFloor } ?? false) || (motion.map { $0 > motionFloor } ?? false) {
            proposed = hz * speedUp
        } else if iou == nil && motion == nil {
            proposed = hz                      // no evidence this pass; don't drift
        } else {
            proposed = hz * slowDown
        }
        return min(max(proposed, bounds.lowerBound), bounds.upperBound)
    }

    // MARK: Sliding rule

    // Sliding scales. The midpoint of each range is the threshold the old binary rules used,
    // so defaults here sit where `iouFloor = 0.6` / `motionFloor = 0.03` used to.
    /// Motion (fraction of the box diagonal per frame) at or below which the scene is "still".
    var motionStill: Double = 0.005
    /// Motion at or above which it is as fast as the controller can usefully react to.
    var motionFast: Double = 0.05
    /// Predicted IoU at or above which the mask is healthy.
    var iouGood: Float = 0.85
    /// Predicted IoU at or below which a stale embedding is assumed to be hurting.
    var iouBad: Float = 0.5

    /// Multiplier applied over one frame at `referenceHz` under full demand / zero demand.
    var speedUp: Double = 1.35
    var slowDown: Double = 0.97
    /// Frame rate the two factors above are quoted at. Only normalizes the exponent; it is
    /// not the camera rate and should not be changed when the camera rate is swept.
    var referenceHz: Double = 30

    /// α: how much of the demand comes from motion rather than predicted IoU.
    ///
    /// This is an experiment axis, not just a tuning knob. α = 1 is pure feedforward — the
    /// cheap signal (box displacement or the IMU) decides alone. α = 0 is pure feedback —
    /// only SAM's predicted IoU decides. Sweeping it answers which signal is actually buying
    /// the adaptation, and α = 0 is the control for the fact that predicted IoU is both an
    /// input here *and* a tempting thing to score runs on.
    ///
    /// When only one signal has a reading, it takes the full weight rather than being scaled
    /// down — otherwise a missing signal would read as "no demand" instead of "no evidence".
    var motionWeight: Double = 0.5

    // MARK: Thermal ceiling

    /// Fraction of the spec's fastest rate allowed in each state. `.fair` is deliberately 1.0 —
    /// in practice it is barely distinguishable from `.nominal`, and spending the adaptation
    /// budget there buys nothing.
    var ceilingNominal: Double = 1.0
    var ceilingFair: Double = 1.0
    var ceilingSerious: Double = 0.5
    var ceilingCritical: Double = 0.25
    /// Multiplies whatever the thermal state allows. Not ratcheted: it's a user setting, not a
    /// noisy measurement.
    var ceilingLowPower: Double = 0.5
    /// How long a *less* serious state has to hold before the ceiling lifts. See `ThermalGate`.
    var thermalReleaseSeconds: Double = 10

    // MARK: Latency budget

    /// Milliseconds of each second left unclaimed. Running a pipeline at exactly 100% of wall
    /// clock leaves nothing for the camera, the preview or anything else on the device, and
    /// the measured latencies are medians — the tail still has to fit somewhere.
    var budgetHeadroomMS: Double = 150
    /// Low-pass on the measured stage latencies. Heavy by default: a single slow frame is
    /// noise, and reacting to it would make the ceiling chatter.
    var budgetSmoothing: Double = 0.9

    // MARK: Dropped frames

    /// How hard a drop rate pulls the ceiling down. The ceiling is `1 / (1 + rate × this)`,
    /// so at sensitivity 1 a steady one-drop-per-frame halves the allowed rate.
    var dropSensitivity: Double = 1.0
    var dropSmoothing: Double = 0.9

    func ceiling(for state: ProcessInfo.ThermalState) -> Double {
        switch state {
        case .nominal: ceilingNominal
        case .fair: ceilingFair
        case .serious: ceilingSerious
        case .critical: ceilingCritical
        @unknown default: ceilingSerious
        }
    }

    // MARK: Loop

    /// How badly this frame wants a fresh embedding, in [0, 1]. `nil` when neither signal had
    /// a reading, which the loop treats as "hold" rather than drifting either way.
    ///
    /// `motion` is this frame's; `iou` is the *previous* frame's, because a predicted IoU is
    /// only known after the decoder has run and so cannot inform the gate it came through.
    /// That one-frame lag was always there — the old code took the step after the decoder, but
    /// the next `shouldEncode` was still a frame away — this just makes it explicit.
    func demand(motion: Double?, iou: Float?) -> Double? {
        let fromMotion = motion.map { level($0, motionStill, motionFast) }
        // Inverted: a *low* IoU is high demand.
        let fromIoU = iou.map { level(Double(iouGood - $0), 0, Double(iouGood - iouBad)) }
        let a = min(max(motionWeight, 0), 1)
        switch (fromMotion, fromIoU) {
        case let (m?, q?): return a * m + (1 - a) * q
        case let (m?, nil): return m       // sole evidence takes full weight; see `motionWeight`
        case let (nil, q?): return q
        case (nil, nil): return nil
        }
    }

    /// Folds one frame's evidence into the target rate. Called **once per frame**, before the
    /// encode gate, so a predictive motion source can still pull an encode forward.
    ///
    /// `dt` is one frame. An earlier version stepped at both call sites and let the wall-clock
    /// gap between them weight the two signals, which silently handed the IoU leg more
    /// authority the longer inference took — so the policy changed behaviour under throttling
    /// for reasons having nothing to do with the policy. `motionWeight` sets the split instead.
    func next(hz: Double, bounds: ClosedRange<Double>, dt: CFTimeInterval,
              motion: Double?, iou: Float?) -> Double {
        guard bounds.lowerBound < bounds.upperBound else { return bounds.lowerBound }
        guard let demand = demand(motion: motion, iou: iou) else { return hz }

        let signed = 2 * demand - 1                    // -1 decay … 0 hold … +1 speed up
        let rate = signed > 0 ? Foundation.log(max(speedUp, 1.0001))
                              : -Foundation.log(min(max(slowDown, 0.0001), 0.9999))
        let steps = max(dt, 0) * max(referenceHz, 1)   // 1.0 == one frame at referenceHz
        let proposed = hz * Foundation.exp(signed * rate * steps)
        return min(max(proposed, bounds.lowerBound), bounds.upperBound)
    }

    /// The lost-track rule, kept separate because it is the one thing that must act on the
    /// frame it is discovered rather than waiting for the next gate — and the one place a
    /// proportional step would be too slow to be any use. Deliberately still binary.
    func recover(hz: Double, bounds: ClosedRange<Double>, plausible: Bool) -> Double {
        plausible ? hz : bounds.upperBound
    }

    /// `x` mapped onto [0, 1] across `lo…hi`, clamped at both ends.
    private func level(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
        guard hi > lo else { return x >= hi ? 1 : 0 }
        return min(max((x - lo) / (hi - lo), 0), 1)
    }
}

/// Thermal state as a ceiling on the encode rate, rather than a term in the loop.
///
/// Thermal is the one signal here that isn't a sliding scale. Merely *transitioning* states
/// means little — `.fair` is barely distinguishable from `.nominal`, and the state can bounce
/// across a boundary in seconds — so this ratchets: the ceiling drops the instant things get
/// worse, and only lifts once the better state has held for `thermalReleaseSeconds`. Without
/// that asymmetry the rate oscillates across the boundary, which is the standard failure mode
/// of thermal control.
///
/// Not thread-safe by design — only ever touched on the camera frame queue, like `EncodeClock`.
struct ThermalGate {

    /// The state the ceiling currently reflects, which lags the observed state on the way down.
    private(set) var applied = ProcessInfo.ThermalState.nominal
    /// Latest ceiling, exposed for telemetry so a run records what it was actually allowed.
    private(set) var ceiling: Double = 1

    private var pending: ProcessInfo.ThermalState?
    private var pendingSince: CFTimeInterval = 0

    mutating func update(_ sample: DeviceSample, at now: CFTimeInterval,
                         policy: StrideController) -> Double {
        guard policy.thermalEnabled else {
            applied = .nominal
            pending = nil
            ceiling = 1
            return 1
        }

        let observed = sample.thermal
        if Self.rank(observed) > Self.rank(applied) {
            applied = observed                 // worse: act now, no waiting
            pending = nil
        } else if Self.rank(observed) < Self.rank(applied) {
            if pending != observed {
                pending = observed
                pendingSince = now
            } else if now - pendingSince >= policy.thermalReleaseSeconds {
                applied = observed
                pending = nil
            }
        } else {
            pending = nil                      // held at the applied state; nothing to release
        }

        ceiling = policy.ceiling(for: applied) * (sample.lowPowerMode ? policy.ceilingLowPower : 1)
        return ceiling
    }

    mutating func reset() {
        applied = .nominal
        pending = nil
        ceiling = 1
    }

    /// `ThermalState` isn't `Comparable`, and the raw values aren't documented as ordered.
    private static func rank(_ state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal: 0
        case .fair: 1
        case .serious: 2
        case .critical: 3
        @unknown default: 2
        }
    }
}

/// Encode latency against the frame budget, as a ceiling in Hz.
///
/// Computes the same quantity the poster's "compute per second of video" panel plots. The
/// decoder runs on every camera frame whatever the stride does, so the encoder may only have
/// whatever is left of one second of wall clock:
///
///     available = 1000 ms − cameraHz × decoderMS − headroom
///     ceiling   = available / encoderMS
///
/// This is the leg that makes "keeping up with the camera" a *controlled* variable rather than
/// an outcome. The poster measured fixed stride 1 at 1001 ms of compute per second of video —
/// i.e. exactly at the wall — and that is the condition this prevents.
///
/// Measurements land at the end of a frame and the ceiling is read at the start of the next,
/// so this carries the same one-frame lag as the IoU signal, for the same reason.
///
/// Not thread-safe by design — frame queue only, like `EncodeClock`.
struct BudgetGate {

    /// EMA over frames where the encoder actually ran (preprocess + encoder).
    private(set) var encoderMS: Double = 0
    /// EMA over every frame (decoder + mask/box), because the decoder is not strided.
    private(set) var decoderMS: Double = 0
    /// Latest ceiling. `.infinity` until there is enough measurement to say anything.
    private(set) var ceilingHz: Double = .infinity

    mutating func observe(encodeMS: Double?, decodeMS: Double, policy: StrideController) {
        let f = min(max(policy.budgetSmoothing, 0), 0.99)
        if let encodeMS, encodeMS > 0 {
            encoderMS = encoderMS == 0 ? encodeMS : encoderMS * f + encodeMS * (1 - f)
        }
        if decodeMS > 0 {
            decoderMS = decoderMS == 0 ? decodeMS : decoderMS * f + decodeMS * (1 - f)
        }
    }

    mutating func update(cameraHz: Double, policy: StrideController) -> Double {
        guard policy.budgetEnabled, encoderMS > 0 else {
            ceilingHz = .infinity
            return .infinity
        }
        let available = 1000 - cameraHz * decoderMS - policy.budgetHeadroomMS
        // Decoding alone can exceed the second — at which point no encode rate is affordable
        // and the bounds' own lower end is the only thing keeping the pipeline alive. Report
        // zero rather than a negative rate and let the caller clamp.
        ceilingHz = max(available, 0) / encoderMS
        return ceilingHz
    }

    mutating func reset() {
        encoderMS = 0
        decoderMS = 0
        ceilingHz = .infinity
    }
}

/// Frames the camera discarded because the pipeline was still busy, as a ceiling multiplier.
///
/// `AVCaptureVideoDataOutput` drops rather than queues (`alwaysDiscardsLateVideoFrames`), and
/// reports each one through `didDrop`. A sustained drop rate is the most direct evidence there
/// is that the pipeline is over-subscribed — it needs no model of what anything costs.
///
/// Caveat worth carrying into the analysis: at stride 1 the decoder alone can exceed the frame
/// period, so drops are *expected and constant* there and this leg will clamp permanently. That
/// is arguably correct behaviour, but it means at low strides this leg is close to a constant
/// throttle rather than a response — check `drop_ceiling` in the CSV before reading a result
/// as adaptation.
///
/// Frame queue only.
struct DropGate {
    private var lastTotal = 0
    private var started = false

    /// Fraction of camera frames the pipeline lost, smoothed. In [0, 1].
    private(set) var rate: Double = 0
    private(set) var ceiling: Double = 1

    mutating func update(totalDropped: Int, policy: StrideController) -> Double {
        // First frame establishes the baseline; the counter is cumulative across the run.
        let delta = started ? max(0, totalDropped - lastTotal) : 0
        lastTotal = totalDropped
        started = true

        // One smoothing step per *camera* frame — the `delta` the camera discarded, then the
        // one it delivered — rather than one step per call. Stepping per delivered frame makes
        // `rate` drops-per-delivered-frame, which is unbounded above and means a pipeline
        // running at half rate reads 1.0 here but 0.5 in the offline port, so the same
        // `dropSensitivity` throttles twice as hard on the phone as the eval says it does.
        //
        // Closed form for `delta` steps toward 1 followed by one step toward 0, which is
        // exactly what the per-frame loop would compute.
        let f = min(max(policy.dropSmoothing, 0), 0.99)
        let decay = Foundation.pow(f, Double(delta))
        rate = (rate * decay + (1 - decay)) * f

        guard policy.dropsEnabled else {
            ceiling = 1
            return 1
        }
        ceiling = 1 / (1 + rate * max(policy.dropSensitivity, 0))
        return ceiling
    }

    mutating func reset() {
        lastTotal = 0
        started = false
        rate = 0
        ceiling = 1
    }
}
