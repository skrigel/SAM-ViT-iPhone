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
    var source: MotionSource { get }
    func start()
    func stop()
    /// Queried before the encode gate. `nil` means "no reading yet" — the controller ignores it.
    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double?
    /// Tracker outcome, fed back after decode.
    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval)
}

extension MotionDetector {
    func start() {}
    func stop() {}
    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval) {}
}

/// The config axis: Codable so it lands in a run's CSV header, CaseIterable so it's a picker.
enum MotionSource: String, Codable, CaseIterable, Hashable {
    /// Box-center displacement. Free — the tracker already computes the box.
    case box
    /// Gyro + accelerometer. Predictive, and catches camera motion the box can't see
    /// (whole-scene pan where the target stays centered in frame).
    case device
    /// Vision translational registration between consecutive frames. Measures scene motion
    /// directly, but costs real time on the frame queue — see `VisionMotionDetector`.
    case vision
    /// Max of box and device. Fires when either says the scene is moving.
    case fused
    /// Always zero: the control condition. Isolates how much adaptation the signal is
    /// actually buying versus the stride mechanism alone.
    case none

    var label: String {
        switch self {
        case .box: "box"; case .device: "imu"; case .vision: "vision"
        case .fused: "fused"; case .none: "off"
        }
    }

    func makeDetector(_ params: MotionParams = MotionParams()) -> MotionDetector {
        switch self {
        case .box:    BoxMotionDetector(params: params)
        case .device: DeviceMotionDetector(params: params)
        case .vision: VisionMotionDetector(params: params)
        case .fused:  FusedMotionDetector(params: params)
        case .none:   NullMotionDetector()
        }
    }
}

/// Per-source tuning. Separate from `MotionSource` so you can sweep gain at a fixed source.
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
    let source = MotionSource.box
    private let params: MotionParams
    private var lastBox: CGRect?
    private var value: Double?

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
        value = smooth(value, raw, params.smoothing)
    }
}

// MARK: - Device motion (predictive)

/// Rotation rate from the gyro, converted to "fraction of frame width per frame": a pan of
/// ω rad/s over dt seconds sweeps ω·dt radians, against a horizontal FOV of ~1.05 rad.
///
/// Sees what the box cannot: a pan that moves the whole scene while the tracked object stays
/// in the same place in frame produces zero box motion but a stale embedding all the same.
final class DeviceMotionDetector: MotionDetector {
    let source = MotionSource.device
    private let params: MotionParams
    private var value: Double?
    private var lastSample: CFTimeInterval = 0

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
        value = smooth(value, raw, params.smoothing)
        return value
        #else
        return nil
        #endif
    }
}

// MARK: - Vision (predictive, not free)

/// Translational registration between consecutive frames, as a fraction of frame width.
///
/// Caveat worth keeping in mind when reading results: this runs *on the frame queue*, so its
/// own cost lands inside the latency it is helping to manage — a detector that costs 3 ms
/// perturbs the pipeline it measures. `FrameResult.motionMS` reports that cost so it can be
/// subtracted. `visionStride` keeps it off most frames.
final class VisionMotionDetector: MotionDetector {
    let source = MotionSource.vision
    private let params: MotionParams
    private let handler = VNSequenceRequestHandler()
    private var previous: CVPixelBuffer?
    private var counter = 0
    private var value: Double?

    init(params: MotionParams) { self.params = params }

    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? {
        counter += 1
        guard counter % max(1, params.visionStride) == 0 else { return value }
        // Retain exactly one previous frame: holding more of the camera's buffer pool
        // starves the capture pipeline and shows up as drops.
        defer { previous = buffer }
        guard let previous else { return value }

        let request = VNTranslationalImageRegistrationRequest(targetedCVPixelBuffer: buffer)
        guard (try? handler.perform([request], on: previous)) != nil,
              let observation = request.results?.first as? VNImageTranslationAlignmentObservation
        else { return value }

        let t = observation.alignmentTransform
        let width = Double(CVPixelBufferGetWidth(buffer))
        guard width > 0 else { return value }
        let raw = (Double(t.tx * t.tx + t.ty * t.ty).squareRoot() / width) * params.gain
        value = smooth(value, raw, params.smoothing)
        return value
    }
}

// MARK: - Composites

/// Max of box and device: fires when either signal says the embedding is going stale.
/// Max rather than sum so one source saturating doesn't drown the other out.
final class FusedMotionDetector: MotionDetector {
    let source = MotionSource.fused
    private let children: [MotionDetector]

    init(params: MotionParams) {
        children = [BoxMotionDetector(params: params), DeviceMotionDetector(params: params)]
    }

    func start() { children.forEach { $0.start() } }
    func stop() { children.forEach { $0.stop() } }

    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? {
        children.compactMap { $0.motion(at: now, buffer: buffer) }.max()
    }

    func observe(box: CGRect, plausible: Bool, at now: CFTimeInterval) {
        children.forEach { $0.observe(box: box, plausible: plausible, at: now) }
    }
}

/// Control condition: the stride controller sees no motion signal at all.
final class NullMotionDetector: MotionDetector {
    let source = MotionSource.none
    func motion(at now: CFTimeInterval, buffer: CVPixelBuffer) -> Double? { nil }
}

// MARK: -

private func smooth(_ old: Double?, _ new: Double, _ factor: Double) -> Double {
    guard let old else { return new }
    let f = min(max(factor, 0), 0.99)
    return old * f + new * (1 - f)
}
