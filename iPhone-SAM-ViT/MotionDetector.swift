import CoreGraphics
import CoreVideo
import Foundation
import QuartzCore
import Vision

#if os(iOS)
import CoreMotion
#endif

/// How much the target moved since the previous frame, as a fraction of the relevant extent
/// (box diagonal for box tracking, frame width for scene motion). Sources are only roughly
/// comparable to each other, which is why `MotionParams` carries a per-source gain.
///
/// Two call sites with different timing, because sources split into two kinds:
///   - **Predictive** (IMU): a reading exists *before* the encode decision, so it can act on
///     the current frame. Implement `motion(at:buffer:)`.
///   - **Reactive** (box): only known *after* the decoder runs, so it acts on the next frame.
///     Implement `observe(box:plausible:at:)` and return the stored value from `motion`.
///
/// Called only on the camera frame queue.
protocol MotionDetector: AnyObject {
    /// Name of the signal set, for telemetry. See `MotionSignals.label`.
    var sourceLabel: String { get }
    func start()
    func stop()
    /// Queried before the encode gate. `nil` means "no reading yet" — the controller ignores it.
    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double?
    /// Tracker outcome, fed back after decode.
    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval)
    /// Breakdown of the last reading, for telemetry only. The controller never sees this.
    var detail: MotionDetail { get }
}

extension MotionDetector {
    func start() {}
    func stop() {}
    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval) {}
    var detail: MotionDetail { MotionDetail() }
}

/// What a reading was made of, split by source. Logged per frame so a fused run is
/// attributable — a combined scalar can't tell you whether the rate went up because the
/// object moved in frame, because the camera panned, or because the whole scene slid.
struct MotionDetail: Hashable, Sendable {
    /// Object displacement in frame, from the tracked box. Free.
    var box: Double = 0
    /// Camera rotation, gyro sweep against the field of view. Free and predictive.
    var rotation: Double = 0
    /// Scene translation, measured by Vision registration. Costs time on the frame queue.
    var vision: Double = 0

    static func max(_ a: MotionDetail, _ b: MotionDetail) -> MotionDetail {
        MotionDetail(box: Swift.max(a.box, b.box),
                     rotation: Swift.max(a.rotation, b.rotation),
                     vision: Swift.max(a.vision, b.vision))
    }
}

/// Which motion signals feed the controller. Factorial rather than an enum of named
/// combinations, for the same reason the control-plane legs are: any subset should be
/// sweepable, and "box plus one more thing" is the comparison that actually isolates what
/// the extra signal buys.
///
/// Box is the base and is on by default. It is free — the tracker already computes the box —
/// so there is no cost argument for running without it, and every published result used it.
/// Turning everything off is the control condition: it isolates how much adaptation the
/// signals are buying versus the stride mechanism alone.
struct MotionSignals: Hashable, Codable {
    /// Box-centre displacement. Free, reactive (known only after the decoder runs).
    var box = true
    /// Gyro rotation rate. Free and *predictive* — a reading exists before the encode gate,
    /// so it can pull an encode onto the current frame. Catches whole-scene pans that leave
    /// the target centred in frame, which produce zero box motion but a stale embedding.
    var imu = false
    /// Vision registration between consecutive frames. The only signal that measures camera
    /// *translation*, and the only one that costs real time on the frame queue to get it —
    /// that cost lands inside the latency it is helping manage, so `motionMS` reports it.
    ///
    /// This is what the accelerometer would have been for, done properly: `userAcceleration`
    /// can't be converted to frame fraction without knowing the subject's distance, whereas
    /// registration reads displacement straight off the image with nothing fitted.
    var vision = false

    /// Deterministic name for the CSV: `box`, `box+imu`, `box+imu+vision`, `off`.
    var label: String {
        var parts: [String] = []
        if box { parts.append("box") }
        if imu { parts.append("imu") }
        if vision { parts.append("vision") }
        return parts.isEmpty ? "off" : parts.joined(separator: "+")
    }

    var isOff: Bool { !box && !imu && !vision }

    func makeDetector(_ params: MotionParams = MotionParams()) -> MotionDetector {
        var children: [MotionDetector] = []
        if box { children.append(BoxMotionDetector(params: params)) }
        if imu { children.append(DeviceMotionDetector(params: params)) }
        if vision { children.append(VisionMotionDetector(params: params)) }
        guard !children.isEmpty else { return NullMotionDetector() }
        // One child still goes through the composite, so the detail breakdown and the
        // combination rule are identical whether or not anything is fused.
        return FusedMotionDetector(children: children, label: label)
    }
}

/// Per-source tuning. Separate from `MotionSignals` so gain can be swept at a fixed signal set.
struct MotionParams: Hashable, Codable {
    /// Scales a source's raw reading onto the common "fraction per frame" axis.
    var gain: Double = 1
    /// Camera horizontal field of view, radians. Converts rotation rate to frame fraction.
    var horizontalFOV: Double = 1.05      // ≈60°, iPhone wide
    /// Vision runs on every Nth frame only; registration is not free.
    var visionStride: Int = 2
    /// Low-pass on the emitted value. 0 = raw, 0.9 = heavy smoothing.
    var smoothing: Double = 0.5
}

// MARK: - Box (reactive)

/// Box-center displacement as a fraction of the box diagonal. Scale-free, so it doesn't
/// bias toward large boxes. This is the heuristic that was inline in FrameWorker.
final class BoxMotionDetector: MotionDetector {
    let sourceLabel = "box"
    private let params: MotionParams
    private var lastBox: CGRect?
    private var value: Double?
    private(set) var detail = MotionDetail()

    init(params: MotionParams) { self.params = params }

    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? { value }

    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval) {
        defer { lastBox = box.isEmpty ? nil : box }
        guard let last = lastBox, !last.isEmpty, !box.isEmpty else { return }
        let dx = box.midX - last.midX
        let dy = box.midY - last.midY
        let diagonal = (last.width * last.width + last.height * last.height).squareRoot()
        guard diagonal > 0 else { return }
        let raw = Double((dx * dx + dy * dy).squareRoot() / diagonal) * params.gain
        detail = MotionDetail(box: raw)
        value = smooth(value, raw, params.smoothing)
    }
}

// MARK: - Device motion (predictive)

/// Gyro rotation rate, converted to "fraction of frame width per frame": a pan of ω rad/s
/// over dt seconds sweeps ω·dt radians, against a horizontal FOV of ~1.05 rad.
///
/// Sees what the box cannot: a pan that moves the whole scene while the tracked object stays
/// in the same place in frame produces zero box motion but a stale embedding all the same.
///
/// Rotation only, deliberately. `userAcceleration` would cover camera *translation*, but
/// converting it to frame fraction needs the subject's distance — without depth any gain is a
/// fitted constant standing in for a missing measurement. `MotionSignals.vision` measures the
/// same quantity properly, straight off the image; enable `MotionSignals.vision` when translation matters.
final class DeviceMotionDetector: MotionDetector {
    let sourceLabel = "imu"
    private let params: MotionParams
    private var value: Double?
    private var lastSample: CFTimeInterval = 0
    private(set) var detail = MotionDetail()

    #if os(iOS)
    private let manager = CMMotionManager()
    #endif

    init(params: MotionParams) { self.params = params }

    func start() {
        #if os(iOS)
        guard manager.isDeviceMotionAvailable else { return }
        // Poll from the frame queue instead of pushing: `startDeviceMotionUpdates()` with no
        // handler keeps `deviceMotion` current without a second queue or any locking.
        manager.deviceMotionUpdateInterval = 1.0 / 60
        manager.startDeviceMotionUpdates()
        #endif
    }

    func stop() {
        #if os(iOS)
        manager.stopDeviceMotionUpdates()
        #endif
    }

    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? {
        #if os(iOS)
        guard let m = manager.deviceMotion else { return value }
        let dt = lastSample > 0 ? min(now - lastSample, 0.25) : 1.0 / 30
        lastSample = now

        let r = m.rotationRate
        // Yaw and pitch sweep the image; roll mostly doesn't translate the scene.
        let sweep = (r.y * r.y + r.x * r.x).squareRoot()
        let raw = (sweep * dt) / max(params.horizontalFOV, 0.01) * params.gain

        detail = MotionDetail(rotation: raw)
        value = smooth(value, raw, params.smoothing)
        return value
        #else
        return nil
        #endif
    }
}

// MARK: - Vision (predictive, not free)

/// Translational registration, as a fraction of frame width **per frame**. Registration runs
/// every `visionStride` frames, so the measured displacement is divided back down by the span
/// it covers — the controller's thresholds are per-frame and shared across sources.
///
/// Caveat worth keeping in mind when reading results: this runs *on the frame queue*, so its
/// own cost lands inside the latency it is helping to manage — a detector that costs 3 ms
/// perturbs the pipeline it measures. `FrameResult.motionMS` reports that cost so it can be
/// subtracted. `visionStride` keeps it off most frames.
final class VisionMotionDetector: MotionDetector {
    let sourceLabel = "vision"
    private let params: MotionParams
    private let handler = VNSequenceRequestHandler()
    private var previous: CVPixelBuffer?
    private var counter = 0
    /// `counter` when `previous` was captured, so the span the registration actually covers
    /// is measured rather than assumed. See the division by `span` below.
    private var previousCounter = 0
    private var value: Double?
    private(set) var detail = MotionDetail()

    init(params: MotionParams) { self.params = params }

    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? {
        counter += 1
        guard counter % max(1, params.visionStride) == 0 else { return value }
        // Retain exactly one previous frame: holding more of the camera's buffer pool
        // starves the capture pipeline and shows up as drops.
        let span = counter - previousCounter
        defer { previous = buffer; previousCounter = counter }
        guard let previous, span > 0 else { return value }

        let request = VNTranslationalImageRegistrationRequest(targetedCVPixelBuffer: buffer)
        guard (try? handler.perform([request], on: previous)) != nil,
              let observation = request.results?.first as? VNImageTranslationAlignmentObservation
        else { return value }

        let t = observation.alignmentTransform
        let width = Double(CVPixelBufferGetWidth(buffer))
        guard width > 0 else { return value }
        // Divided by `span`: registration runs every `visionStride` frames, so the
        // displacement it reports covers that many frames, while every other detector —
        // and the thresholds all of them are compared against — is on a per-frame axis.
        // Without this, raising `visionStride` to make the detector cheaper also silently
        // scales its reading up, and the signal looks more urgent the less often it runs.
        let raw = (Double(t.tx * t.tx + t.ty * t.ty).squareRoot() / width)
            * params.gain / Double(span)
        detail = MotionDetail(vision: raw)
        value = smooth(value, raw, params.smoothing)
        return value
    }
}

// MARK: - Composites

/// Max over its children: fires when any signal says the embedding is going stale.
/// Max rather than sum so one source saturating doesn't drown the others out, and so adding
/// a child can only ever raise the reading — which keeps `fused` and `fusedVision`
/// comparable as a cost ladder rather than two differently-scaled signals.
final class FusedMotionDetector: MotionDetector {
    let sourceLabel: String
    private let children: [MotionDetector]

    init(children: [MotionDetector], label: String) {
        self.children = children
        self.sourceLabel = label
    }

    func start() { children.forEach { $0.start() } }
    func stop() { children.forEach { $0.stop() } }

    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? {
        children.compactMap { $0.motion(at: now, buffer: buffer) }.max()
    }

    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval) {
        children.forEach { $0.observe(box: box, plausible: plausible, at: now) }
    }

    var detail: MotionDetail {
        children.map(\.detail).reduce(MotionDetail(), MotionDetail.max)
    }
}

/// Control condition: the stride controller sees no motion signal at all.
final class NullMotionDetector: MotionDetector {
    let sourceLabel = "off"
    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? { nil }
}

// MARK: -

private func smooth(_ old: Double?, _ new: Double, _ factor: Double) -> Double {
    guard let old else { return new }
    let f = min(max(factor, 0), 0.99)
    return old * f + new * (1 - f)
}
