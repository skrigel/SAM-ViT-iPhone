import CoreGraphics
import CoreVideo
import Foundation
import QuartzCore
import os

enum TrackingMode: String, CaseIterable, Codable, Sendable {
    case baseline, frameBank, frameBankGPU
    var isFrameBank: Bool { self != .baseline }
    var label: String {
        switch self {
        case .baseline: return "Box feedback"
        case .frameBank: return "Frame bank (verification)"
        case .frameBankGPU: return "Frame bank (GPU test)"
        }
    }
}

/// One processed frame, handed to the UI.
struct FrameResult: @unchecked Sendable {
    var generation: UInt64 = 0
    var presenceLogit: Float? = nil
    var memoryAttentionMS: Double = 0
    var memoryEncoderMS: Double = 0
    var bankFrames: Int = 0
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
    /// Shift the box by the object's recent velocity before prompting, so it sits where the object
    /// is going rather than where it was. +6.6 J&F on DAVIS (video_eval/EXPERIMENTS.md, section 3).
    var predictMotion = true
    /// Weight of the newest velocity measurement (the rest is the running estimate).
    var velocitySmoothing: CGFloat = 0.5
    /// Velocity is multiplied by this after a failed update, so a lost track doesn't fly off.
    var velocityDecayOnFailure: CGFloat = 0.7
    /// Remember what the object looks like (its embedding fingerprint from the first frame), reject masks
    /// that don't look like it, and search the whole image for it after a few failures in a row.
    /// +2.9 J&F on DAVIS at stride 1, +4.0 at stride 4 (video_eval/EXPERIMENTS.md, section 7).
    var reidentify = true
    /// Minimum cosine similarity between a mask's fingerprint and the remembered one.
    var reidThreshold: Float = 0.8
    /// Failed frames in a row before searching the whole image.
    var reidLostAfter = 3
    /// How fast the remembered appearance adapts to each accepted mask.
    var reidAdapt: Float = 0.1

    private let segmenter: Segmenter
    private weak var camera: CameraSource?
    private let lock = NSLock()
    private var generation: UInt64 = 0
    private var mode: TrackingMode = .baseline
    private var activeGeneration: UInt64 = .max // frame-queue only
    private var activeSize = CGSize.zero
    private var frameBank: FrameBankTracker? // frame-queue only
    private var prompt: CGRect?         // frame pixels; guarded by lock
    private var dropped = 0             // guarded by lock
    private var spec: StrideSpec = .every(1)   // guarded by lock
    private var cameraHz: Double = 30          // guarded by lock
    private var forceNextEncode = true         // guarded by lock
    private var pendingDetector: MotionDetector?   // guarded by lock; swapped in on the frame queue
    private var resetMotion = true                 // guarded by lock; set by setPrompt

    // Frame-queue only: `process` is serial, so these need no lock.
    // Motion prediction. Times are when the image behind a box was captured: with a reused
    // embedding that's the last encode, not this frame.
    private var velocity = CGVector.zero          // box centre, frame pixels per second
    private var lastCenter = CGPoint.zero
    private var lastCenterTime: CFTimeInterval?
    private var promptTime: CFTimeInterval = 0    // image time the current prompt was measured on
    private var embeddingTime: CFTimeInterval = 0 // capture time of the cached embedding
    // Re-identification.
    private var reference: [Float]?               // remembered appearance (unit vector)
    private var failures = 0                      // failed frames in a row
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
        self.camera = camera
        camera.onFrame = { [self] buffer in process(buffer) }
        camera.onDrop = { [self] in lock.withLock { dropped += 1 } }
    }

    @discardableResult
    func setPrompt(_ rect: CGRect?) -> UInt64 {
        let token = lock.withLock {
            generation &+= 1
            prompt = rect
            // A new prompt invalidates the tracking state; start it on a fresh embedding.
            forceNextEncode = true; resetMotion = true
            return generation
        }
        // Release the old history even if capture has stopped; never mutate it concurrently.
        camera?.onFrameQueue { [weak self] in
            guard let self, self.isCurrent(token), self.activeGeneration != token else { return }
            self.frameBank?.reset()
        }
        return token
    }

    @discardableResult
    func setMode(_ mode: TrackingMode) -> UInt64 {
        lock.withLock {
            self.mode = mode
            generation &+= 1
            prompt = nil
            forceNextEncode = true
            resetMotion = true
            return generation
        }
    }

    func isCurrent(_ token: UInt64) -> Bool { lock.withLock { generation == token } }

    private func emit(_ output: FrameResult, token: UInt64) {
        guard isCurrent(token) else { return }
        var stamped = output
        stamped.generation = token
        publish?(stamped)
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
        let (current, drops, spec, cameraHz, forced, token, mode) = lock.withLock {
            let f = forceNextEncode
            forceNextEncode = false
            return (prompt, dropped, self.spec, self.cameraHz, f, generation, self.mode)
        }

        if activeSize != .zero && activeSize != size && current != nil && mode.isFrameBank {
            frameBank?.reset()
            lock.withLock { if generation == token { prompt = nil } }
            var output = result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                                drops: drops, spec: spec, motion: 0, motionMS: 0, start: frameStart,
                                error: "Camera dimensions changed. Select the object again.")
            output.generation = token
            emit(output, token: token)
            activeSize = size
            return
        }
        if activeGeneration != token || activeSize != size {
            frameBank?.reset()
            clock.reset()
            velocity = .zero; reference = nil; failures = 0; lastCenterTime = nil
            activeGeneration = token
            activeSize = size
        }
        if mode.isFrameBank {
            processFrameBank(buffer, current: current, size: size, drops: drops,
                             cameraHz: cameraHz, token: token, start: frameStart, accelerated: mode == .frameBankGPU)
            return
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
            emit(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0,
                            start: frameStart, error: nil), token: token)
            return
        }

        do {
            let now = CACurrentMediaTime()

            // Queried before the gate so predictive sources (IMU, Vision) can pull an encode
            // forward on *this* frame. Reactive sources (box) return last frame's reading.
            let motionStart = CACurrentMediaTime()
            let motion = Signposts.frames.withIntervalSignpost(Signposts.motionName) {
                detector.motion(at: now, buffer: buffer)
            }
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

            // Signposted only when it actually runs, so the interval count in a trace is the
            // encode count: the stride is readable off the timeline without the CSV.
            let timing = willEncode
                ? try Signposts.frames.withIntervalSignpost(Signposts.encodeName) {
                    try segmenter.encode(buffer)
                }
                : nil

            // A new prompt starts with no motion: velocity measured from the drawn box onwards.
            if lock.withLock({ defer { resetMotion = false }; return resetMotion }) {
                velocity = .zero
                lastCenter = CGPoint(x: current.midX, y: current.midY)
                lastCenterTime = nil
                promptTime = now
                reference = nil
                failures = 0
            }
            if willEncode {
                embeddingTime = now
                if lastCenterTime == nil { lastCenterTime = now }
            }

            // The box sent to SAM: moved along the velocity for the time since it was measured.
            var sent = predictMotion ? predicted(current, toTime: embeddingTime, in: size) : current
            var decoded = try Signposts.frames.withIntervalSignpost(Signposts.decodeName) {
                try segmenter.decode(box: sent)
            }
            var base = current            // the prompt this frame started from (compare-and-set token)

            // Re-identification: does the mask still look like the object we started with?
            var appearanceOK = true
            if reidentify {
                if reference == nil {
                    reference = decoded.fingerprint     // first frame: the drawn box defines the object
                } else if !looksLikeObject(decoded.fingerprint) {
                    appearanceOK = false
                    // Lost for a while: look for the object everywhere, at its last known size.
                    if failures + 1 >= reidLostAfter, let reference,
                       let candidate = segmenter.searchBox(reference: reference, size: current.size) {
                        // Same name as the ordinary decode: a re-id retry is a second decoder
                        // run on the same frame, and its cost belongs in the decoder's total.
                        let retry = try Signposts.frames.withIntervalSignpost(Signposts.decodeName) {
                            try segmenter.decode(box: candidate)
                        }
                        if looksLikeObject(retry.fingerprint),
                           lock.withLock({ () -> Bool in
                               guard generation == token, prompt == current else { return false }
                               prompt = candidate
                               return true
                           }) {
                            decoded = retry
                            sent = candidate
                            base = candidate
                            appearanceOK = true
                            // Start motion afresh from the recovered position.
                            velocity = .zero
                            promptTime = embeddingTime
                            lastCenter = CGPoint(x: candidate.midX, y: candidate.midY)
                            lastCenterTime = embeddingTime
                        }
                    }
                }
            }

            let frameArea = size.width * size.height
            let oldArea = max(sent.width * sent.height, 1)
            let newArea = decoded.box.width * decoded.box.height
            let plausible = appearanceOK
                && decoded.iou >= minIoUToTrack
                && !decoded.box.isEmpty
                && newArea <= oldArea * maxAreaChange
                && newArea >= oldArea / maxAreaChange
                && newArea <= frameArea * maxFrameCoverage

            if plausible {
                let next = decoded.box
                    .insetBy(dx: -boxMargin * decoded.box.width, dy: -boxMargin * decoded.box.height)
                    .intersection(CGRect(origin: .zero, size: size))
                // Don't overwrite a prompt the user set while this frame was in flight.
                let updated = lock.withLock { () -> Bool in
                    guard generation == token, prompt == base else { return false }
                    prompt = next
                    return true
                }
                if updated {
                    promptTime = embeddingTime
                    // A box from a newer image than the last one: update the velocity estimate.
                    if let lastTime = lastCenterTime, embeddingTime > lastTime {
                        let dt = CGFloat(embeddingTime - lastTime)
                        let center = CGPoint(x: decoded.box.midX, y: decoded.box.midY)
                        let a = velocitySmoothing
                        velocity = CGVector(dx: a * (center.x - lastCenter.x) / dt + (1 - a) * velocity.dx,
                                            dy: a * (center.y - lastCenter.y) / dt + (1 - a) * velocity.dy)
                        lastCenter = center
                        lastCenterTime = embeddingTime
                    }
                }
            } else {
                velocity = CGVector(dx: velocity.dx * velocityDecayOnFailure, dy: velocity.dy * velocityDecayOnFailure)
            }

            if reidentify {
                failures = plausible ? 0 : failures + 1
                // Let the remembered appearance follow slow changes (turning, lighting).
                if plausible, let f = decoded.fingerprint, let r = reference {
                    let a = reidAdapt
                    let mixed = zip(r, f).map { (1 - a) * $0 + a * $1 }
                    let n = mixed.reduce(0) { $0 + $1 * $1 }.squareRoot() + 1e-6
                    reference = mixed.map { $0 / n }
                }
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

            emit(result(size: size, mask: decoded.mask, encoded: willEncode, timing: timing,
                            decoded: decoded, drops: drops, spec: spec,
                            motion: motion ?? 0, motionMS: motionMS,
                            start: frameStart, error: nil), token: token)
        } catch {
            emit(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0,
                            start: frameStart, error: error.localizedDescription), token: token)
        }
    }

    private func processFrameBank(_ buffer: CVPixelBuffer, current: CGRect?, size: CGSize,
                                  drops: Int, cameraHz: Double, token: UInt64, start: CFTimeInterval, accelerated: Bool) {
        var mask: CGImage?, output: FrameBankTracker.Output?, errorText: String?
        var preprocessMS = 0.0, renderMS = 0.0
        if let current {
            do {
                if frameBank?.accelerated != accelerated {
                    frameBank = nil
                    frameBank = try FrameBankTracker(directory: FrameBankTracker.bundledDirectory(), accelerated: accelerated)
                }
                let t = CACurrentMediaTime()
                let image = try FrameBankImage.prepare(buffer)
                preprocessMS = (CACurrentMediaTime() - t) * 1000
                guard isCurrent(token) else { frameBank?.reset(); return }
                let box = [Float(current.minX / size.width * 1024), Float(current.minY / size.height * 1024),
                           Float(current.maxX / size.width * 1024), Float(current.maxY / size.height * 1024)]
                output = try frameBank?.process(image: image, box: box)
                guard isCurrent(token) else { frameBank?.reset(); return }
                if let output {
                    let t = CACurrentMediaTime()
                    mask = FrameBankImage.overlay(output.logits, width: Int(size.width), height: Int(size.height))
                    renderMS = (CACurrentMediaTime() - t) * 1000
                }
            } catch {
                frameBank?.reset()
                errorText = error.localizedDescription
                // Require a new selection: never silently reinitialize an old box on a later frame.
                lock.withLock { if generation == token { prompt = nil } }
            }
        }
        clock.cameraHz = cameraHz
        clock.setTarget(hz: cameraHz)
        if output != nil { _ = clock.shouldEncode(now: start, force: true) }
        var result = FrameResult(frameSize: size, mask: mask, encoded: output != nil,
            preprocessMS: preprocessMS, encoderMS: output?.encoderMS ?? 0,
            decoderMS: output?.decoderMS ?? 0, maskBoxMS: renderMS,
            totalMS: (CACurrentMediaTime() - start) * 1000, iou: 0, dropped: drops,
            timestamp: CACurrentMediaTime(), error: errorText, strideLabel: "frame bank: every processed frame",
            encodeHzTarget: cameraHz, encodeHzRealized: clock.realizedHz, realizedStride: clock.realizedStride,
            motionSource: .none, motion: 0, motionMS: 0)
        result.presenceLogit = output?.presenceLogit
        result.memoryAttentionMS = output?.attentionMS ?? 0
        result.memoryEncoderMS = output?.memoryMS ?? 0
        result.bankFrames = output?.frames ?? 0
        emit(result, token: token)
    }

    private func looksLikeObject(_ fingerprint: [Float]?) -> Bool {
        guard let fingerprint, let reference else { return false }
        return zip(fingerprint, reference).reduce(0) { $0 + $1.0 * $1.1 } >= reidThreshold
    }

    /// `box` (measured on an image from `promptTime`) moved along the velocity to an image taken at `time`.
    /// Keeps at least half the box on screen, then clips to the frame.
    private func predicted(_ box: CGRect, toTime time: CFTimeInterval, in size: CGSize) -> CGRect {
        let dt = CGFloat(time - promptTime)
        guard dt > 0 else { return box }
        var moved = box.offsetBy(dx: velocity.dx * dt, dy: velocity.dy * dt)
        moved.origin.x = min(max(moved.origin.x, -box.width / 2), size.width - box.width / 2)
        moved.origin.y = min(max(moved.origin.y, -box.height / 2), size.height - box.height / 2)
        let clipped = moved.intersection(CGRect(origin: .zero, size: size))
        return clipped.isNull || clipped.isEmpty ? box : clipped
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
