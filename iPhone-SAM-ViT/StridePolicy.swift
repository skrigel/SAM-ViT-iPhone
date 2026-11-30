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
    private var recent: [CFTimeInterval] = []   // encode timestamps, trailing window

    /// Window used for the realized-rate readout.
    private let window: CFTimeInterval = 2.0

    mutating func setTarget(hz: Double) {
        targetHz = max(0.1, hz)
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
        recent.removeAll()
    }
}

/// Minimal adaptive controller. Runs continuous Hz internally (never snapped to the integer
/// grid — the whole point of adaptive is landing *between* the fixed points) and only clamps
/// to the spec's bounds. For `.every`, the bounds collapse so this is a no-op by construction.
struct StrideController {

    /// Predicted IoU below which a stale embedding is assumed to be hurting.
    var iouFloor: Float = 0.6
    /// Fraction of the box diagonal per frame above which motion is "fast".
    var motionFloor: Double = 0.03
    /// Multiplicative step per frame toward the fast / slow end.
    var speedUp: Double = 1.35
    var slowDown: Double = 0.97

    /// Folds one frame's evidence into the target rate.
    ///
    /// `iou` and `motion` are independently optional because they arrive at different points
    /// in the frame: a predictive motion source is read *before* the encode gate (so it can
    /// pull an encode forward), while IoU only exists *after* the decoder runs. Each call
    /// passes what it knows and leaves the rest nil.
    func next(hz: Double, bounds: ClosedRange<Double>,
              iou: Float?, motion: Double?, plausible: Bool) -> Double {
        guard bounds.lowerBound < bounds.upperBound else { return bounds.lowerBound }

        let proposed: Double
        if !plausible {
            // Tracking failed outright — cheapest, highest-value rule in the system.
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
}
