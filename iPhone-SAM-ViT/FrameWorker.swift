import CoreGraphics
import CoreVideo
import Foundation
import QuartzCore
import os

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
    let motionSource: String
    /// The detector's reading this frame, or 0 when it had none.
    let motion: Double
    /// What the detector itself cost. Vision registration is not free, and its cost lands
    /// inside the latency being managed — subtract it before comparing sources.
    let motionMS: Double
    /// The reading split by source, so a fused run is attributable to object motion vs
    /// camera rotation vs scene translation.
    let motionDetail: MotionDetail

    // Controller telemetry. Logged per frame so a realized stride can be attributed rather
    // than just observed.
    /// Blended [0, 1] demand the controller acted on, or 0 when it had no evidence at all.
    let demand: Double
    /// Fraction of the spec's fastest rate the thermal gate allowed, after the ratchet.
    let thermalCeiling: Double
    /// The thermal state the ceiling reflects, which lags the observed state on the way down.
    let thermalApplied: String
    /// Encode rate the latency budget allowed, in Hz. `.infinity` when the leg is off.
    let budgetCeilingHz: Double
    /// Fraction of the fastest rate the drop gate allowed, and the rate it saw.
    let dropCeiling: Double
    let dropRate: Double
    /// Ceiling the controller was actually clamped to this frame, after every leg. Logged
    /// rather than reconstructed, because "did a leg bind?" cannot be answered from
    /// `encodeHzTarget`: the target is clamped to this, so the two are *equal* exactly when
    /// a leg is working. `.infinity` on frames with no controller (no prompt, frame bank).
    let boundsUpperHz: Double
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
    /// Thermal / low-power state. Shared with `RunModel` so the controller and the CSV see
    /// the same samples rather than two independently-polled views of the same 1 Hz signal.
    private let monitor: DeviceMonitor
    /// Frame-bank mode (FrameBankTracker): memory replaces box feedback, motion prediction, re-ID and stride.
    /// Set from the main actor via `setFrameBank`; read on the frame queue under the lock.
    private var frameBank: FrameBankTracker?     // guarded by lock
    private var useFrameBank = false             // guarded by lock
    private let lock = NSLock()
    private var prompt: CGRect?         // frame pixels; guarded by lock
    private var dropped = 0             // guarded by lock
    private var spec: StrideSpec = .every(1)   // guarded by lock
    private var cameraHz: Double = 30          // guarded by lock
    private var forceNextEncode = true         // guarded by lock
    private var pendingDetector: MotionDetector?   // guarded by lock; swapped in on the frame queue
    private var resetMotion = true                 // guarded by lock; set by setPrompt
    /// Guarded by lock; set by `configure` only. Separate from `forceNextEncode`, which a new
    /// prompt also sets: redrawing a box should not throw away a thermal ratchet or a latency
    /// EMA that is still describing the device correctly.
    private var resetGates = true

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
    private var detector: MotionDetector = BoxMotionDetector(params: MotionParams())
    private var thermalGate = ThermalGate()
    private var budgetGate = BudgetGate()
    private var dropGate = DropGate()
    /// Previous frame's predicted IoU, fed into this frame's step. A predicted IoU is only
    /// known after the decoder runs, so it can never inform the gate it came through.
    private var lastIoU: Float?
    /// When the controller last stepped, so the step is scaled by one frame of elapsed time.
    private var lastStep: CFTimeInterval = 0
    /// This frame's clamped ceiling, for telemetry. See `FrameResult.boundsUpperHz`.
    private var boundsUpperHz: Double = .infinity

    /// Guarded by lock: swept from the main actor, read on the frame queue.
    private var controller = StrideController()

    init(segmenter: Segmenter, monitor: DeviceMonitor) {
        self.segmenter = segmenter
        self.monitor = monitor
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
            if rect != nil { forceNextEncode = true; resetMotion = true }
        }
    }

    /// Switches frame-bank mode. Tracking restarts from the current box on the next frame.
    func setFrameBank(_ tracker: FrameBankTracker?, enabled: Bool) {
        lock.withLock {
            frameBank = tracker
            useFrameBank = enabled && tracker != nil
            forceNextEncode = true
            resetMotion = true
        }
    }

    /// The experiment knobs. Free to change — they take effect on the next frame.
    /// `motion: nil` leaves the current detector alone.
    func configure(stride: StrideSpec, cameraHz: Double,
                   motion: MotionSignals? = nil, motionParams: MotionParams = MotionParams(),
                   controller: StrideController = StrideController()) {
        let replacement = motion.map { $0.makeDetector(motionParams) }
        lock.withLock {
            self.spec = stride
            self.cameraHz = cameraHz
            self.controller = controller
            self.forceNextEncode = true
            // A policy change invalidates every leg's accumulated state: carrying the previous
            // config's EMAs and ratchet into the next one contaminates the start of an A/B.
            self.resetGates = true
            // Built here but started/stopped on the frame queue, so the old detector is never
            // torn down while `process` is mid-read of it.
            if let replacement { self.pendingDetector = replacement }
        }
    }

    private func process(_ buffer: CVPixelBuffer) {
        let frameStart = CACurrentMediaTime()
        let size = CGSize(width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        let (current, drops, spec, cameraHz, policy, forced, clearGates) = lock.withLock {
            let f = forceNextEncode
            let g = resetGates
            forceNextEncode = false
            resetGates = false
            return (prompt, dropped, self.spec, self.cameraHz, self.controller, f, g)
        }

        // Swap detectors here rather than in `configure`, so the outgoing one is never
        // stopped while this queue is mid-read of it.
        if let pending = lock.withLock({ defer { pendingDetector = nil }; return pendingDetector }) {
            detector.stop()
            detector = pending
            detector.start()
        }

        let rateChanged = clock.cameraHz != cameraHz
        if rateChanged {
            clock.cameraHz = cameraHz
            clock.setTarget(hz: spec.initialHz(cameraHz: cameraHz))
            clock.reset()
        }
        if clearGates || rateChanged {
            thermalGate.reset()
            budgetGate.reset()
            dropGate.reset()
            boundsUpperHz = .infinity
        }
        if forced {
            clock.setTarget(hz: spec.initialHz(cameraHz: cameraHz))
            lastIoU = nil
            lastStep = 0
        }

        guard let current else {
            // No prompt yet: nothing to track, and the clock shouldn't start ticking.
            boundsUpperHz = .infinity   // no controller ran; don't report the last prompt's ceiling
            publish?(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0, demand: 0,
                            start: frameStart, error: nil))
            return
        }

        if let tracker = lock.withLock({ useFrameBank ? frameBank : nil }) {
            processFrameBank(buffer, box: current, tracker: tracker, size: size, drops: drops, spec: spec,
                             start: frameStart)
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

            // The three device legs act as ceilings on the bounds rather than terms in the
            // loop: motion and IoU say how much work is needed, these say how much is
            // affordable. Recomputed from current state every frame, so none of them latch —
            // when the device recovers the ceiling lifts and the loop climbs back up. What
            // they cannot do is raise the rate *above* `spec.upperBound`, which is what keeps
            // a device signal from ever adding work. Thermal in particular is a coarse
            // ratchet, and mixing a signal that moves on minutes into a loop that steps on
            // frames would just make the loop chatter.
            //
            // All three are left inert under a fixed `.every`, whose bounds are collapsed on
            // purpose — those runs are the experiment's controls and have to stay pinned.
            let specBounds = spec.hzBounds(cameraHz: cameraHz)
            let thermalCeiling = thermalGate.update(monitor.current, at: now, policy: policy)
            let dropCeiling = dropGate.update(totalDropped: drops, policy: policy)
            let budgetHz = budgetGate.update(cameraHz: cameraHz, policy: policy)

            let bounds: ClosedRange<Double>
            if specBounds.lowerBound < specBounds.upperBound {
                // Most restrictive leg wins. `budgetHz` is absolute Hz; the other two scale.
                let allowed = min(specBounds.upperBound * thermalCeiling * dropCeiling, budgetHz)
                bounds = specBounds.lowerBound...max(specBounds.lowerBound, allowed)
            } else {
                bounds = specBounds
            }
            boundsUpperHz = bounds.upperBound

            let dt = lastStep > 0 ? min(now - lastStep, 0.25) : 1 / max(cameraHz, 1)
            lastStep = now

            // `bounds` already carries the device-state ceiling (or not, per the policy), so
            // both rules below adapt within whatever headroom the device allows. That is the
            // only difference between `.legacy` and `.legacyState`.
            let demand: Double
            if policy.usesLegacyStep {
                // Published behaviour: motion steps here, IoU steps again after the decoder.
                demand = 0
                clock.setTarget(hz: policy.legacyNext(
                    hz: clock.targetHz, bounds: bounds,
                    iou: nil, motion: motion, plausible: true
                ))
            } else {
                // One step per frame, blending this frame's motion with the previous frame's
                // IoU (the only IoU that can exist before the gate). Taken here, ahead of the
                // gate, so a predictive source can still pull an encode forward onto this frame.
                demand = policy.demand(motion: motion, iou: lastIoU) ?? 0
                clock.setTarget(hz: policy.next(
                    hz: clock.targetHz, bounds: bounds, dt: dt,
                    motion: motion, iou: lastIoU
                ))
            }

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
            // Every decode this frame cost, which is not the same as `decoded`'s own cost: a
            // re-id retry runs the decoder a second time and the budget leg has to be charged
            // for both, whether or not the retry is the one that ends up being kept.
            var decodeCostMS = decoded.decoderMS + decoded.maskBoxMS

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
                        decodeCostMS += retry.decoderMS + retry.maskBoxMS
                        if looksLikeObject(retry.fingerprint),
                           lock.withLock({ () -> Bool in
                               guard prompt == current else { return false }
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
                    guard prompt == base else { return false }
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

            // Reactive half: hand the tracker outcome to the detector, then close the loop.
            detector.observe(box: decoded.box, plausible: plausible, at: now)
            lastIoU = decoded.iou
            if policy.usesLegacyStep {
                clock.setTarget(hz: policy.legacyNext(
                    hz: clock.targetHz, bounds: bounds,
                    iou: decoded.iou, motion: nil, plausible: plausible
                ))
            } else {
                // The IoU was stashed above for next frame's step; the only thing that acts
                // *now* is the lost-track rule, which can't afford to wait a frame.
                clock.setTarget(hz: policy.recover(hz: clock.targetHz, bounds: bounds,
                                                   plausible: plausible))
            }

            // Stage costs for the budget leg. Measured at the end of the frame and read at the
            // start of the next, the same one-frame lag the IoU signal carries.
            budgetGate.observe(
                encodeMS: timing.map { $0.preprocessMS + $0.encoderMS },
                decodeMS: decodeCostMS,
                policy: policy
            )

            publish?(result(size: size, mask: decoded.mask, encoded: willEncode, timing: timing,
                            decoded: decoded, drops: drops, spec: spec,
                            motion: motion ?? 0, motionMS: motionMS, demand: demand,
                            start: frameStart, error: nil))
        } catch {
            publish?(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0, demand: 0,
                            start: frameStart, error: error.localizedDescription))
        }
    }

    /// Frame-bank mode: every frame is encoded; the drawn box only starts the track (a new box restarts it).
    /// The box is not updated from the mask: the memory does the tracking.
    private func processFrameBank(_ buffer: CVPixelBuffer, box: CGRect, tracker: FrameBankTracker, size: CGSize,
                                  drops: Int, spec: StrideSpec, start: CFTimeInterval) {
        let restart = lock.withLock { defer { resetMotion = false }; return resetMotion } || !tracker.isTracking
        do {
            let out = restart ? try tracker.start(buffer, box: box) : try tracker.track(buffer)
            let now = CACurrentMediaTime()
            publish?(FrameResult(
                frameSize: size, mask: out.mask, encoded: true,
                preprocessMS: out.preprocessMS, encoderMS: out.encoderMS,
                // "decoder" here is everything after the encoder: memory attention + mask decoder + memory encoder.
                decoderMS: out.memoryAttentionMS + out.decoderMS + out.memoryEncoderMS,
                maskBoxMS: out.maskBoxMS, totalMS: (now - start) * 1000,
                iou: out.visible, dropped: drops, timestamp: now, error: nil,
                strideLabel: "frame bank", encodeHzTarget: clock.cameraHz, encodeHzRealized: 0, realizedStride: 1,
                motionSource: detector.sourceLabel, motion: 0, motionMS: 0, motionDetail: MotionDetail(),
                demand: 0, thermalCeiling: 1, thermalApplied: "nominal",
                budgetCeilingHz: .infinity, dropCeiling: 1, dropRate: 0,
                boundsUpperHz: .infinity))
        } catch {
            publish?(result(size: size, mask: nil, encoded: false, timing: nil, decoded: nil,
                            drops: drops, spec: spec, motion: 0, motionMS: 0, demand: 0,
                            start: start, error: error.localizedDescription))
        }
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
                        demand: Double, start: CFTimeInterval, error: String?) -> FrameResult {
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
            motionSource: detector.sourceLabel, motion: motion, motionMS: motionMS,
            motionDetail: detector.detail, demand: demand,
            thermalCeiling: thermalGate.ceiling, thermalApplied: Self.label(thermalGate.applied),
            budgetCeilingHz: budgetGate.ceilingHz,
            dropCeiling: dropGate.ceiling, dropRate: dropGate.rate,
            boundsUpperHz: boundsUpperHz
        )
    }

    private static func label(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
