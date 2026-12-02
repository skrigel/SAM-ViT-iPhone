// Runs the app's FrameBankTracker.swift over a list of DAVIS tracking jobs and saves every mask, so
// eval_framebank_davis.py can score them with the same J&F code as video_eval/eval_davis.py.
//
// Built and run by eval_framebank_davis.py; by hand:
//   swiftc -O framebank_check/dump_masks/main.swift iPhone-SAM-ViT/FrameBankTracker.swift iPhone-SAM-ViT/Signposts.swift \
//       -o /tmp/fbdump
//   /tmp/fbdump <repo> <davis> <jobs.json> <out dir>
//
// jobs.json: [{"video": "dog", "object": 1, "box": [x, y, w, h], "frames": [0, 1, 2, ...]}, ...]
//   box in 480p frame pixels on frames[0]; only the listed frames are given to the tracker (real-time drops).
// Output per job: <video>_<object>.bin, one 256x256 mask per listed frame, packed 8 pixels per byte (MSB first,
// row-major), covering the whole frame as the app draws it. timing.json: per-stage milliseconds of every frame.
import Foundation
import CoreML
import CoreImage
import ImageIO

struct Job: Decodable { let video: String; let object: Int; let box: [Double]; let frames: [Int] }

let args = CommandLine.arguments
let repo = args[1], davis = args[2], jobsPath = args[3], outDir = args[4]
let jobs = try! JSONDecoder().decode([Job].self, from: Data(contentsOf: URL(fileURLWithPath: jobsPath)))
try! FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
let ci = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

/// A DAVIS JPEG as a BGRA pixel buffer, like a camera frame.
func frameBuffer(_ path: String) -> CVPixelBuffer {
    let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil)!
    let img = CGImageSourceCreateImageAtIndex(src, 0, nil)!
    var pb: CVPixelBuffer?
    CVPixelBufferCreate(nil, img.width, img.height, kCVPixelFormatType_32BGRA,
                        [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary, &pb)
    ci.render(CIImage(cgImage: img), to: pb!, bounds: CGRect(x: 0, y: 0, width: img.width, height: img.height),
              colorSpace: nil)
    return pb!
}

/// The app's mask image (256x256 RGBA, alpha > 0 where the logit is positive) as packed bits.
func packedBits(_ image: CGImage?) -> [UInt8] {
    var bits = [UInt8](repeating: 0, count: 256 * 256 / 8)
    guard let image, let data = image.dataProvider?.data, let p = CFDataGetBytePtr(data) else { return bits }
    let stride = image.bytesPerRow
    for y in 0..<256 { for x in 0..<256 where p[y * stride + x * 4 + 3] > 0 {
        let i = y * 256 + x
        bits[i >> 3] |= UInt8(0x80 >> (i & 7))
    } }
    return bits
}

let tracker = FrameBankTracker()
let loaded = DispatchSemaphore(value: 0)
Task { try! await tracker.load(directory: URL(fileURLWithPath: "\(repo)/iPhone-SAM-ViT/Models/FrameBank")); loaded.signal() }
loaded.wait()

var timing: [[String: Double]] = []
let start = Date()
for (n, job) in jobs.enumerated() {
    let dir = "\(davis)/JPEGImages/480p/\(job.video)"
    let names = try! FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".jpg") }.sorted()
    var out = Data()
    for (k, i) in job.frames.enumerated() {
        let pb = frameBuffer("\(dir)/\(names[i])")
        let o = k == 0
            ? try! tracker.start(pb, box: CGRect(x: job.box[0], y: job.box[1], width: job.box[2], height: job.box[3]))
            : try! tracker.track(pb)
        out.append(contentsOf: packedBits(o.mask))
        if k > 0 {
            timing.append(["encoder": o.encoderMS, "memory_attention": o.memoryAttentionMS, "decoder": o.decoderMS,
                           "memory_encoder": o.memoryEncoderMS, "preprocess": o.preprocessMS, "maskbox": o.maskBoxMS])
        }
    }
    try! out.write(to: URL(fileURLWithPath: "\(outDir)/\(job.video)_\(job.object).bin"))
    print("[\(n + 1)/\(jobs.count)] \(job.video) object \(job.object): \(job.frames.count) frames "
          + "(\(Int(Date().timeIntervalSince(start)))s)")
    fflush(stdout)
}
try! JSONSerialization.data(withJSONObject: timing).write(to: URL(fileURLWithPath: "\(outDir)/timing.json"))
