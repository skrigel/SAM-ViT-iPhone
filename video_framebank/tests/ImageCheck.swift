import Foundation
import CoreVideo

@main struct ImageCheck {
    static func main() throws {
        let root = URL(fileURLWithPath: CommandLine.arguments[1])
        for (w,h) in [(720,1280),(37,19),(1,1),(1024,1024),(2048,1025)] {
            let name = "\(w)x\(h)"
            let rgb = [UInt8](try Data(contentsOf: root.appendingPathComponent(name + ".rgb")))
            let expected = try FrameBankTracker.readFloats(root.appendingPathComponent(name + ".f32"))
            let actual = try FrameBankTracker.values(FrameBankImage.normalizedRGB(rgb, width: w, height: h))
            let optimized = try FrameBankTracker.values(FrameBankImage.normalizedRGB(rgb, width: w, height: h, optimizedResize: true))
            let direct = try FrameBankTracker.values(FrameBankImage.normalizedRGB(rgb, width: w, height: h, optimizedResize: true, directInput: true))
            precondition(direct == actual, "Direct input mismatch \(name)")
            precondition(optimized == actual, "Optimized resize mismatch \(name)")
            let error = zip(actual, expected).map { abs($0-$1) }.max()!
            print("preprocessing error", name, error); fflush(stdout)
            precondition(error == 0, "Pillow mismatch \(name): \(error)")
            if w == 37 {
                var buffer: CVPixelBuffer?
                precondition(CVPixelBufferCreate(nil,w,h,kCVPixelFormatType_32BGRA,nil,&buffer) == kCVReturnSuccess)
                let b = buffer!
                CVPixelBufferLockBaseAddress(b, [])
                let p = CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to: UInt8.self)
                let stride = CVPixelBufferGetBytesPerRow(b)
                for y in 0..<h { for x in 0..<w {
                    let i = (y*w+x)*3, j = y*stride+x*4
                    p[j]=rgb[i+2];p[j+1]=rgb[i+1];p[j+2]=rgb[i];p[j+3]=255
                } }
                CVPixelBufferUnlockBaseAddress(b, [])
                let camera = try FrameBankTracker.values(FrameBankImage.prepare(b))
                precondition(camera == expected, "BGRA row stride or channel order")
            }
            print("exact Pillow preprocessing:",name)
        }
    }
}
