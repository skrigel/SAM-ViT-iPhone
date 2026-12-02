// Runs the app's FrameBankTracker.swift on DAVIS 2017 frames on a Mac, under phone-like conditions, and reports how
// well the tracked box overlaps the ground truth. Uses the app's own Swift code and Core ML models, no Python.
//
// Build and run from the repo root:
//   swiftc -O framebank_check/main.swift iPhone-SAM-ViT/FrameBankTracker.swift iPhone-SAM-ViT/Signposts.swift \
//       -o /tmp/fbcheck
//   FBQUICK=1 /tmp/fbcheck "$PWD" ../data/DAVIS dog      # 480p, every frame only
//   /tmp/fbcheck "$PWD" ../data/DAVIS dog                # also 1920x1080, every 3rd frame, portrait
//
// The ground-truth box covers every annotated object, so use single-object videos (dog, camel, car-roundabout, ...).
// FBDEBUG=1 runs 6 frames of the first condition only.
import Foundation
import CoreML
import CoreImage
import ImageIO

let repo = CommandLine.arguments[1], davis = CommandLine.arguments[2], video = CommandLine.arguments[3]
let ci = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

func cgImage(_ path: String) -> CGImage {
    let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil)!
    return CGImageSourceCreateImageAtIndex(src, 0, nil)!
}
/// Frame as a BGRA buffer like the camera's: scaled to `w`x`h`, optionally rotated 90° (portrait).
func buffer(_ img: CGImage, w: Int, h: Int, portrait: Bool) -> CVPixelBuffer {
    var ciImg = CIImage(cgImage: img)
    if portrait { ciImg = ciImg.oriented(.right) }
    let ow = portrait ? h : w, oh = portrait ? w : h
    ciImg = ciImg.transformed(by: CGAffineTransform(scaleX: CGFloat(ow) / ciImg.extent.width, y: CGFloat(oh) / ciImg.extent.height))
    var pb: CVPixelBuffer?
    CVPixelBufferCreate(nil, ow, oh, kCVPixelFormatType_32BGRA,
                        [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary, &pb)
    ci.render(ciImg, to: pb!, bounds: CGRect(x: 0, y: 0, width: ow, height: oh), colorSpace: nil)
    return pb!
}
/// Ground-truth box of object 1 in the (possibly rotated/scaled) frame.
func gtBox(_ path: String, w: Int, h: Int, portrait: Bool) -> CGRect {
    let img = cgImage(path)
    let iw = img.width, ih = img.height
    var px = [UInt8](repeating: 0, count: iw * ih)
    let ctx = CGContext(data: &px, width: iw, height: ih, bitsPerComponent: 8, bytesPerRow: iw,
                        space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: iw, height: ih))
    var x0 = iw, y0 = ih, x1 = -1, y1 = -1
    for y in 0..<ih { for x in 0..<iw where px[y * iw + x] > 0 { x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y) } }
    if x1 < 0 { return .zero }
    var r = CGRect(x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1)
    if portrait { r = CGRect(x: CGFloat(ih) - r.maxY, y: r.minX, width: r.height, height: r.width) }  // rotate 90° clockwise
    let sx = CGFloat(portrait ? h : w) / CGFloat(portrait ? ih : iw), sy = CGFloat(portrait ? w : h) / CGFloat(portrait ? iw : ih)
    return CGRect(x: r.minX * sx, y: r.minY * sy, width: r.width * sx, height: r.height * sy)
}
func iou(_ a: CGRect, _ b: CGRect) -> Double {
    let i = a.intersection(b); if i.isNull || a.isEmpty || b.isEmpty { return 0 }
    let ia = Double(i.width * i.height); return ia / (Double(a.width * a.height) + Double(b.width * b.height) - ia)
}

let tracker = FrameBankTracker()
let sem = DispatchSemaphore(value: 0)
Task { try! await tracker.load(directory: URL(fileURLWithPath: "\(repo)/iPhone-SAM-ViT/Models/FrameBank")); sem.signal() }
sem.wait()

let jpgDir = "\(davis)/JPEGImages/480p/\(video)", annDir = "\(davis)/Annotations/480p/\(video)"
let names = try! FileManager.default.contentsOfDirectory(atPath: jpgDir).filter { $0.hasSuffix(".jpg") }.sorted()
let frames = names.map { cgImage("\(jpgDir)/\($0)") }

let configs = (ProcessInfo.processInfo.environment["FBDEBUG"] ?? ProcessInfo.processInfo.environment["FBQUICK"]) != nil ? [("480p, every frame", 854, 480, 1, false)] :
    [("480p, every frame", 854, 480, 1, false), ("1920x1080, every frame", 1920, 1080, 1, false),
     ("480p, every 3rd frame", 854, 480, 3, false), ("portrait 1080x1920", 1920, 1080, 1, true)]
for (label, w, h, step, portrait) in configs {
    var ious: [Double] = [], firstBox = CGRect.zero, lastBox = CGRect.zero, lastGT = CGRect.zero, bigMasks = 0
    for i in stride(from: 0, to: ProcessInfo.processInfo.environment["FBDEBUG"] != nil ? 6 : frames.count, by: step) {
        let pb = buffer(frames[i], w: w, h: h, portrait: portrait)
        let gt = gtBox("\(annDir)/\(names[i].replacingOccurrences(of: ".jpg", with: ".png"))", w: w, h: h, portrait: portrait)
        let out = i == 0 ? try! tracker.start(pb, box: gt) : try! tracker.track(pb)
        if i == 0 { firstBox = out.box } else { ious.append(iou(out.box, gt)) }
        let fw = CGFloat(portrait ? h : w), fh = CGFloat(portrait ? w : h)
        if out.box.width * out.box.height > 0.5 * fw * fh { bigMasks += 1 }   // mask box covering most of the frame
        lastBox = out.box; lastGT = gt
    }
    let mean = ious.reduce(0, +) / Double(max(ious.count, 1))
    print(String(format: "%-24@ box IoU %.2f over %d frames, frames with a frame-filling mask: %d", label as NSString, mean, ious.count, bigMasks))
    print("    first box \(firstBox.integral), last box \(lastBox.integral), last GT \(lastGT.integral)")
}
