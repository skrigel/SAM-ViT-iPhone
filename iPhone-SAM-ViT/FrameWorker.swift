import CoreGraphics
import CoreVideo
import Foundation
import QuartzCore

/// One processed frame, handed to the UI.
struct FrameResult: @unchecked Sendable {
    let frameSize: CGSize
    let mask: CGImage?
    /// True when the encoder ran this frame (false means the cached embedding was reused).
    let encoded: Bool

    // Per-stage, matching the PDF's breakdown. Summed views are below for the HUD.
    let preprocessMS: Double
    let encoderMS: Double
    let decoderMS: Double
    let maskBoxMS: Double
    /// Whole-frame wall time: everything `process` did, including the motion detector.
    let totalMS: Double

    let iou: Float
    let dropped: Int
    let timestamp: CFTimeInterval
    let error: String?

    var encodeMS: Double { preprocessMS + encoderMS }
    var decodeMS: Double { decoderMS + maskBoxMS }

    // Stride telemetry. Logged per frame so a run is self-describing.
    let strideLabel: String
    let encodeHzTarget: Double
    let encodeHzRealized: Double
    let realizedStride: Double

    // Motion telemetry.
    let motionSource: MotionSource
    /// The detector's reading this frame, or 0 when it had none.
    let motion: Double
    /// What the detector itself cost. Vision registration is not free, and its cost lands
    /// inside the latency being managed — subtract it before comparing sources.
    let motionMS: Double
}

/// Runs on the camera's frame queue, one frame at a time.
/// Owns the prompt and does app-level tracking: each frame's mask box prompts the next frame.
/// This is where StridePolicy (encode or reuse the embedding) plugs in.
final class FrameWorker: @unchecked Sendable {

    var publish: (@Sendable (FrameResult) -> Void)?

    /// Below this predicted IoU, keep the old box instead of following the mask (likely lost).
    var minIoUToTrack: Float = 0.5
    /// Grow each tracked box a little so a moving object stays inside the next prompt.
    /// Keep this small: when the mask just fills the prompt box, the margin compounds every frame.
    var boxMargin: CGFloat = 0.02
    /// Reject an update whose area changes by more than this factor in one frame (runaway / lost).
    var maxAreaChange: CGFloat = 1.25
    /// Reject an update that covers more than this fraction of the frame.
    var maxFrameCoverage: CGFloat = 0.6

    private let segmenter: Segmenter
    private let lock = NSLock()
    private var prompt: CGRect?         // frame pixels; guarded by lock
    private var dropped = 0             // guarded by lock
    private var spec: StrideSpec = .every(1)   // guarded by lock
    private var cameraHz: Double = 30          // guarded by lock
    private var forceNextEncode = true         // guarded by lock
    private var pendingDetector: MotionDetector?   // guarded by lock; swapped in on the frame queue

    // Frame-queue only: `process` is serial, so these need no lock.
    private var clock = EncodeClock()
    private let controller = StrideController()
    private var detector: MotionDetector = BoxMotionDetector(params: MotionParams())

    init(segmenter: Segmenter) {
        self.segmenter = segmenter
        detector.start()
    }

    deinit { detector.stop() }

    /// Wired here (a nonisolated type) so the closures aren't inferred as main-actor isolated.
    func attach(to camera: CameraSource) {
        camera.onFrame = { [self] buffer in process(buffer) }
        camera.onDrop = { [self] in lock.withLock { dropped += 1 } }
    }

    func setPrompt(_ rect: CGRect?) {
        lock.withLock {
            prompt = rect
            // A new prompt invalidates the tracking state; start it on a fresh embedding.
            if rect != nil { forceNextEncode = true }
        }
    }

    /// The experiment knobs. Free to change — they take effect on the next frame.
    /// `motion: nil` leaves the current detector alone.
    func configure(stride: StrideSpec, cameraHz: Double,
                   motion: MotionSource? = nil, motionParams: MotionParams = MotionParams()) {
        let replacement = motion.map { $0.makeDetector(motionParams) }
        lock.withLock {
            self.spec = stride
            self.cameraHz = cameraHz
            self.forceNextEncode = true
            // Built here but started/stopped on the frame queue, so the old detector is never
            // torn down while `process` is mid-read of it.
            if let replacement { self.pendingDetector = replacement }
        }
    }

    private func process(_ buffer: CVPixelBuffer) {
        let frameStart = CACurrentMediaTime()
        let size = CGSize(width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        let (current, drops, spec, cameraHz, forced) = lock.withLock {
            let f = forceNextEncode
            forceNextEncode = false
            return (prompt, dropped, self.spec, self.cameraHz, f)
        }

        // Swap detectors here rather than in `configure`, so the outgoing one is never
        // stopped while this queue is mid-read of it.
        if let pending = lock.withLock({ defer { pendingDetector = nil }; return pendingDetector }) {
            detector.stop()
            detector = pending
            detector.start()
        }

        if clock.cameraHz != cameraHz {
            clock.cameraHz = cameraHz
            clock.setTarget(hz: spec.initialHz(cameraHz: cameraHz))
            clock.reset()
        }
        if forced {
            clock.setTarget(hz: spec.initialHz(cameraHz: cameraHz))
        }

        guard let current else {
            // No prompt yet: nothing to track, and the clock shouldn't start ticking.
            publish?(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0,
                            start: frameStart, error: nil))
            return
        }

        do {
            let now = CACurrentMediaTime()

            // Queried before the gate so predictive sources (IMU, Vision) can pull an encode
            // forward on *this* frame. Reactive sources (box) return last frame's reading.
            let motionStart = CACurrentMediaTime()
            let motion = detector.motion(at: now, buffer: buffer)
            let motionMS = (CACurrentMediaTime() - motionStart) * 1000

            // A predictive source can raise the rate before the deadline check below.
            clock.setTarget(hz: controller.next(
                hz: clock.targetHz,
                bounds: spec.hzBounds(cameraHz: cameraHz),
                iou: nil,
                motion: motion,
                plausible: true
            ))

            // The embedding is required by `decode`, so the first frame after a prompt
            // must encode regardless of the deadline.
            let mustEncode = forced || !segmenter.hasEmbedding
            let willEncode = clock.shouldEncode(now: now, force: mustEncode)

            let timing = willEncode ? try segmenter.encode(buffer) : nil
            let decoded = try segmenter.decode(box: current)

            let frameArea = size.width * size.height
            let oldArea = max(current.width * current.height, 1)
            let newArea = decoded.box.width * decoded.box.height
            let plausible = decoded.iou >= minIoUToTrack
                && !decoded.box.isEmpty
                && newArea <= oldArea * maxAreaChange
                && newArea >= oldArea / maxAreaChange
                && newArea <= frameArea * maxFrameCoverage

            if plausible {
                let next = decoded.box
                    .insetBy(dx: -boxMargin * decoded.box.width, dy: -boxMargin * decoded.box.height)
                    .intersection(CGRect(origin: .zero, size: size))
                // Don't overwrite a prompt the user set while this frame was in flight.
                lock.withLock { if prompt == current { prompt = next } }
            }

            // Reactive half: hand the tracker outcome to the detector, then fold the IoU and
            // the plausibility gate in. For `.every`, bounds collapse and this is inert.
            detector.observe(box: decoded.box, plausible: plausible, at: now)
            clock.setTarget(hz: controller.next(
                hz: clock.targetHz,
                bounds: spec.hzBounds(cameraHz: cameraHz),
                iou: decoded.iou,
                motion: nil,
                plausible: plausible
            ))

            publish?(result(size: size, mask: decoded.mask, encoded: willEncode, timing: timing,
                            decoded: decoded, drops: drops, spec: spec,
                            motion: motion ?? 0, motionMS: motionMS,
                            start: frameStart, error: nil))
        } catch {
            publish?(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0,
                            start: frameStart, error: error.localizedDescription))
        }
    }

    private func result(size: CGSize, mask: CGImage?, encoded: Bool,
                        timing: Segmenter.EncodeTiming?, decoded: Segmenter.Decoded?,
                        drops: Int, spec: StrideSpec, motion: Double, motionMS: Double,
                        start: CFTimeInterval, error: String?) -> FrameResult {
        let now = CACurrentMediaTime()
        return FrameResult(
            frameSize: size, mask: mask, encoded: encoded,
            preprocessMS: timing?.preprocessMS ?? 0,
            encoderMS: timing?.encoderMS ?? 0,
            decoderMS: decoded?.decoderMS ?? 0,
            maskBoxMS: decoded?.maskBoxMS ?? 0,
            totalMS: (now - start) * 1000,
            iou: decoded?.iou ?? 0, dropped: drops, timestamp: now, error: error,
            strideLabel: spec.label, encodeHzTarget: clock.targetHz,
            encodeHzRealized: clock.realizedHz, realizedStride: clock.realizedStride,
            motionSource: detector.source, motion: motion, motionMS: motionMS
        )
    }
}
