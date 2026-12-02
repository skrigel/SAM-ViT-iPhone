import Foundation
import CoreGraphics
import CoreVideo

// Test doubles for capture and baseline inference. The production FrameWorker is unchanged.
final class CameraSource: @unchecked Sendable {
    var onFrame: ((CVPixelBuffer) -> Void)?
    var onDrop: (() -> Void)?
    let queue = DispatchQueue(label: "test.frames")
    func onFrameQueue(_ work: @escaping @Sendable () -> Void) { queue.async(execute: work) }
}
final class Segmenter {
    struct EncodeTiming { let preprocessMS: Double = 0; let encoderMS: Double = 0 }
    struct Decoded {
        let mask: CGImage? = nil
        let box = CGRect(x: 1, y: 1, width: 5, height: 5)
        let iou: Float = 1
        let decoderMS: Double = 0
        let maskBoxMS: Double = 0
        let fingerprint: [Float]? = nil
    }
    var hasEmbedding = false
    var started: (() -> Void)?
    var finish: (() -> Void)?
    func encode(_ buffer: CVPixelBuffer) throws -> EncodeTiming {
        started?(); finish?(); hasEmbedding = true; return EncodeTiming()
    }
    func decode(box: CGRect) throws -> Decoded { Decoded() }
    func searchBox(reference: [Float], size: CGSize) -> CGRect? { nil }
}
final class Results: @unchecked Sendable {
    let lock = NSLock()
    var rows: [FrameResult] = []
    func append(_ row: FrameResult) { lock.withLock { rows.append(row) } }
}
@main struct WorkerCheck {
    static func main() {
        let camera = CameraSource(), segmenter = Segmenter()
        let worker = FrameWorker(segmenter: segmenter), results = Results()
        worker.attach(to: camera); worker.publish = { results.append($0) }
        worker.reidentify = false; worker.predictMotion = false
        var optional: CVPixelBuffer?
        precondition(CVPixelBufferCreate(nil, 16, 16, kCVPixelFormatType_32BGRA, nil, &optional) == kCVReturnSuccess)
        let buffer = optional!
        let box = CGRect(x: 1, y: 1, width: 5, height: 5)
        for reset in 0..<4 {
            let started = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
            segmenter.started = { started.signal() }; segmenter.finish = { release.wait() }
            let old = worker.setPrompt(box)
            camera.queue.async { camera.onFrame?(buffer) }
            precondition(started.wait(timeout: .now() + 5) == .success)
            switch reset {
            case 0: worker.setPrompt(nil)
            case 1: worker.setPrompt(box) // identical rectangle still starts a new session
            case 2: worker.setMode(.frameBank)
            default: worker.setMode(.frameBankGPU)
            }
            precondition(!worker.isCurrent(old))
            release.signal(); camera.queue.sync {}
            precondition(results.rows.isEmpty, "Stale frame was published")
            worker.setMode(.baseline)
        }
        segmenter.started = nil; segmenter.finish = nil
        let current = worker.setPrompt(box)
        camera.queue.sync { camera.onFrame?(buffer) }
        precondition(results.rows.count == 1 && results.rows[0].generation == current)
        worker.setPrompt(nil)
        precondition(!worker.isCurrent(results.rows[0].generation), "Queued UI result accepted after Clear")
        print("Worker checks passed: clear, same-box reselect, mode change during inference, queued result invalidation")
    }
}
