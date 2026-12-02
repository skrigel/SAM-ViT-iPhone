import Foundation
import CoreML

@main struct NativeCheck {
    static func main() throws {
        let args = CommandLine.arguments
        let fixture = URL(fileURLWithPath: args[1])
        let tracker = try FrameBankTracker(directory: URL(fileURLWithPath: args[2]), accelerated: args.contains("--gpu"))
        let out = URL(fileURLWithPath: args[3])
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        // Same rectangle may be reselected: resetting must not depend on box equality.
        let box: [Float] = [380 * 1024 / 1280, 355 * 1024 / 720, 890 * 1024 / 1280, 665 * 1024 / 720]
        var first: [Float] = []
        for i in 0..<18 {
            let rgb = [UInt8](try Data(contentsOf: fixture.appendingPathComponent(String(format:"rgb_%03d.bin", i))))
            let image = try FrameBankImage.normalizedRGB(rgb, width: 1280, height: 720)
            if i == 0 {
                let actual = try FrameBankTracker.values(image)
                let expected = try FrameBankTracker.readFloats(fixture.appendingPathComponent("image_000.f32"))
                let error = zip(actual, expected).map { abs($0-$1) }.max()!
                print("preprocess max error", error)
                precondition(error < 0.000001)
            }
            let result = try tracker.process(image: image, box: box)
            let mask = FrameBankImage.binaryMask(result.logits, width: 1280, height: 720)
            try Data(mask).write(to: out.appendingPathComponent(String(format:"mask_%03d.bin", i)))
            if i == 0 { first = result.logits }
            print("frame", i, "bank", tracker.bank.recent.count, "pointers", tracker.bank.pointers.count)
            print("timing_ms", result.encoderMS, result.attentionMS, result.decoderMS, result.memoryMS)
            fflush(stdout)
        }
        precondition(tracker.bank.recent.count == 6 && tracker.bank.pointers.count == 15)
        tracker.reset()
        precondition(tracker.bank.nextIndex == 0 && tracker.bank.prompt == nil && tracker.bank.recent.isEmpty && tracker.bank.pointers.isEmpty)
        let rgb = [UInt8](try Data(contentsOf: fixture.appendingPathComponent("rgb_000.bin")))
        let image = try FrameBankImage.normalizedRGB(rgb, width: 1280, height: 720)
        let repeated = try tracker.process(image: image, box: box)
        let error = zip(first, repeated.logits).map { abs($0-$1) }.max()!
        precondition(error < 0.000001)
        print("reset replay max error", error)
        do {
            _ = try tracker.process(image: FrameBankTracker.array([0], shape: [1]), box: box)
            fatalError("Accepted malformed image")
        } catch {
            precondition(tracker.bank.nextIndex == 0 && tracker.bank.prompt == nil)
            print("prediction error clears bank")
        }
    }
}
