import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
import QuartzCore

/// On-device encoder accuracy check: how far each encoder / compute-unit combination is from the correct output,
/// measured on this phone (Params → Encoder accuracy check).
///
/// Test set, built on a Mac by `encoder_check/make_encoder_check.py` and bundled from `EncoderCheck/`: the first
/// frame of each DAVIS 2017 val video (30 images, 61 objects), already letterboxed to 512×512 the way
/// `Segmenter.encode` does it, so the phone sees the very pixels PyTorch saw. For every object the manifest holds the
/// box prompt, the ground-truth mask and PyTorch FP32's mask, both 256×256.
///
/// Every variant runs through the app's own `Segmenter` (letterbox → encoder → `SAMPromptDecoderFixed` on the GPU,
/// box prompt, best of 4 masks). Only the encoder and its compute unit change, so any difference is the encoder's.
/// Scored on the 256×256 low-res mask, inside the unpadded image region, exactly like the Python script:
///   mIoU vs ground truth    accuracy, comparable with PyTorch FP32's own score (the reference row)
///   agreement with FP32     mask IoU against PyTorch FP32 on the same input: pure numerical error, 100 = identical
enum EncoderCheck {

    struct Variant: Sendable {
        let label: String
        let model: String          // compiled model name in the app bundle
        let units: MLComputeUnits
        let unitsName: String
    }

    /// Keep in sync with VARIANTS in encoder_check/make_encoder_check.py, so phone and Mac rows line up.
    static let variants: [Variant] = [
        Variant(label: "Stock, GPU", model: "SAMImageEncoder", units: .cpuAndGPU, unitsName: "cpuAndGPU"),
        Variant(label: "Stock, Neural Engine", model: "SAMImageEncoder", units: .cpuAndNeuralEngine,
                unitsName: "cpuAndNeuralEngine"),
        Variant(label: "Stock, all (Core ML picks)", model: "SAMImageEncoder", units: .all, unitsName: "all"),
        Variant(label: "Stock, CPU", model: "SAMImageEncoder", units: .cpuOnly, unitsName: "cpuOnly"),
        Variant(label: "ANE-safe, Neural Engine", model: "SAMImageEncoderANE", units: .cpuAndNeuralEngine,
                unitsName: "cpuAndNeuralEngine"),
        Variant(label: "ANE-safe, GPU", model: "SAMImageEncoderANE", units: .cpuAndGPU, unitsName: "cpuAndGPU"),
    ]

    struct Result: Sendable, Identifiable {
        var id: String { label }
        let label: String
        let model: String
        let units: String
        let miouGT: Double          // percent
        let agreementFP32: Double   // percent
        let encoderP50: Double      // ms, model only (no letterbox)
        let encoderP90: Double
        let loadMS: Double          // includes the first-time Neural Engine compile
        let objects: Int
        let thermalStart: String
        let thermalEnd: String
        let error: String?
    }

    struct Report: Sendable {
        let referenceLabel: String
        let referenceMIoU: Double
        let results: [Result]
        let csvURL: URL
    }

    // MARK: - Manifest (encoder_check.json)

    private struct Manifest: Decodable {
        struct Reference: Decodable { let label: String; let miou: Double }
        struct Object: Decodable { let box: [Double]; let gt: String; let ref: String }
        struct Item: Decodable { let image: String; let video: String; let rows: Int; let cols: Int; let objects: [Object] }
        let objects: Int
        let reference: Reference
        let items: [Item]
    }

    private struct TestImage {
        let video: String
        let pixels: CVPixelBuffer
        let rows: Int, cols: Int                         // valid region of the 256×256 mask
        let objects: [(box: CGRect, gt: [Bool], ref: [Bool])]
    }

    enum CheckError: LocalizedError {
        case missing(String), badImage(String), badMask
        var errorDescription: String? {
            switch self {
            case .missing(let name): "\(name) is not in the app bundle."
            case .badImage(let name): "Couldn't read \(name)."
            case .badMask: "A test mask doesn't decode to 256×256."
            }
        }
    }

    static let side = 256

    // MARK: - Run

    /// Runs every variant and appends the results to `<outputDirectory>/encoder_check.csv` (one row per variant,
    /// plus the FP32 reference) and writes per-object IoUs to `encoder_check_objects-<stamp>.csv`.
    /// Slow (tens of seconds per variant, more on the first Neural Engine load): call it off the main thread.
    /// `locate(name, extension)` finds bundled resources; the default is the app bundle.
    static func run(
        outputDirectory: URL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0],
        locate: (String, String) -> URL? = { Bundle.main.url(forResource: $0, withExtension: $1) },
        progress: @Sendable (String) -> Void = { _ in }
    ) async throws -> Report {
        progress("Loading test images…")
        guard let manifestURL = locate("encoder_check", "json") else { throw CheckError.missing("encoder_check.json") }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        let images = try manifest.items.map { item in
            // Stored as .pngdata so Xcode copies the PNG bytes unchanged (it re-encodes .png files for iOS).
            guard let url = locate(item.image, "pngdata") else { throw CheckError.missing(item.image + ".pngdata") }
            return TestImage(
                video: item.video, pixels: try pixelBuffer(png: url), rows: item.rows, cols: item.cols,
                objects: try item.objects.map { o in
                    (CGRect(x: o.box[0], y: o.box[1], width: o.box[2], height: o.box[3]),
                     try unpack(o.gt), try unpack(o.ref))
                })
        }

        let stamp = stampFormatter.string(from: Date())
        var results: [Result] = []
        var perObject = ["variant,video,object,iou_gt,iou_fp32"]

        for (k, variant) in variants.enumerated() {
            if Task.isCancelled { break }
            let thermalStart = thermalLabel()
            progress("\(k + 1)/\(variants.count) \(variant.label): loading…")
            do {
                guard let modelURL = locate(variant.model, "mlmodelc") ?? locate(variant.model, "mlpackage") else {
                    throw CheckError.missing(variant.model)
                }
                let segmenter = Segmenter()
                let loadStart = CACurrentMediaTime()
                try await segmenter.load(encoderUnits: variant.units, decoderUnits: .cpuAndGPU, encoderURL: modelURL)
                let loadMS = (CACurrentMediaTime() - loadStart) * 1000

                // Warm-up: the first predictions on a unit are slow (allocation, ANE program load).
                for _ in 0..<2 { try segmenter.encode(images[0].pixels) }

                var encoderMS: [Double] = [], gtIoU: [Double] = [], refIoU: [Double] = []
                for (i, image) in images.enumerated() {
                    if i % 5 == 0 { progress("\(k + 1)/\(variants.count) \(variant.label): image \(i + 1)/\(images.count)") }
                    encoderMS.append(try segmenter.encode(image.pixels).encoderMS)
                    for (j, object) in image.objects.enumerated() {
                        let mask = try bits(of: segmenter.decode(box: object.box))
                        let g = iou(mask, object.gt, rows: image.rows, cols: image.cols)
                        let r = iou(mask, object.ref, rows: image.rows, cols: image.cols)
                        gtIoU.append(g)
                        refIoU.append(r)
                        perObject.append("\(csv(variant.label)),\(image.video),\(j + 1),\(fmt(g, 4)),\(fmt(r, 4))")
                    }
                }
                results.append(Result(
                    label: variant.label, model: variant.model, units: variant.unitsName,
                    miouGT: 100 * mean(gtIoU), agreementFP32: 100 * mean(refIoU),
                    encoderP50: percentile(encoderMS, 0.5), encoderP90: percentile(encoderMS, 0.9),
                    loadMS: loadMS, objects: gtIoU.count,
                    thermalStart: thermalStart, thermalEnd: thermalLabel(), error: nil))
            } catch {
                results.append(Result(
                    label: variant.label, model: variant.model, units: variant.unitsName,
                    miouGT: .nan, agreementFP32: .nan, encoderP50: .nan, encoderP90: .nan, loadMS: .nan,
                    objects: 0, thermalStart: thermalStart, thermalEnd: thermalLabel(),
                    error: error.localizedDescription))
            }
        }

        // Write results.
        progress("Writing CSV…")
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let csvURL = outputDirectory.appendingPathComponent("encoder_check.csv")
        let header = "timestamp,device,variant,model,units,miou_gt,agreement_fp32,encoder_p50_ms,encoder_p90_ms,"
            + "load_ms,objects,thermal_start,thermal_end,error"
        let device = csv(deviceModel())          // "iPhone18,1" has a comma
        var lines = ["\(stamp),\(device),\(csv(manifest.reference.label)),PyTorch,fp32,"
                     + "\(fmt(manifest.reference.miou, 2)),100,,,,\(manifest.objects),,,"]
        for r in results {
            lines.append([stamp, device, csv(r.label), r.model, r.units, fmt(r.miouGT, 2), fmt(r.agreementFP32, 2),
                          fmt(r.encoderP50, 2), fmt(r.encoderP90, 2), fmt(r.loadMS, 0), "\(r.objects)",
                          r.thermalStart, r.thermalEnd, csv(r.error ?? "")].joined(separator: ","))
        }
        try append(lines, header: header, to: csvURL)
        try (perObject.joined(separator: "\n") + "\n").write(
            to: outputDirectory.appendingPathComponent("encoder_check_objects-\(stamp).csv"),
            atomically: true, encoding: .utf8)
        return Report(referenceLabel: manifest.reference.label, referenceMIoU: manifest.reference.miou,
                      results: results, csvURL: csvURL)
    }

    // MARK: - Helpers

    /// PNG → 512×512 BGRA buffer, drawn in the image's own colour space so no colour matching changes the pixels.
    static func pixelBuffer(png url: URL) throws -> CVPixelBuffer {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw CheckError.badImage(url.lastPathComponent)
        }
        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary
        CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA, attributes, &buffer)
        guard let buffer else { throw CheckError.badImage(url.lastPathComponent) }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let space = image.colorSpace ?? CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: image.width, height: image.height,
            bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: space,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ) else { throw CheckError.badImage(url.lastPathComponent) }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return buffer
    }

    /// base64 of numpy.packbits: MSB first, row-major 256×256.
    private static func unpack(_ base64: String) throws -> [Bool] {
        guard let data = Data(base64Encoded: base64), data.count == side * side / 8 else { throw CheckError.badMask }
        var out = [Bool](repeating: false, count: side * side)
        for (i, byte) in data.enumerated() {
            for b in 0..<8 where byte & (0x80 >> b) != 0 { out[i * 8 + b] = true }
        }
        return out
    }

    /// The decoded mask as 256×256 bools: Segmenter renders logit > 0 as alpha 120, nothing elsewhere.
    private static func bits(of decoded: Segmenter.Decoded) -> [Bool] {
        var out = [Bool](repeating: false, count: side * side)
        guard let image = decoded.mask, let data = image.dataProvider?.data as Data? else { return out }
        let width = min(image.width, side), height = min(image.height, side)
        data.withUnsafeBytes { (p: UnsafeRawBufferPointer) in
            for y in 0..<height {
                for x in 0..<width where p[y * image.bytesPerRow + x * 4 + 3] > 0 { out[y * side + x] = true }
            }
        }
        return out
    }

    /// Same as the Python `iou`: both empty counts as a perfect match.
    private static func iou(_ a: [Bool], _ b: [Bool], rows: Int, cols: Int) -> Double {
        var inter = 0, union = 0
        for y in 0..<rows {
            for x in 0..<cols {
                let p = a[y * side + x], q = b[y * side + x]
                if p && q { inter += 1 }
                if p || q { union += 1 }
            }
        }
        return union == 0 ? 1 : Double(inter) / Double(union)
    }

    private static func mean(_ v: [Double]) -> Double { v.isEmpty ? .nan : v.reduce(0, +) / Double(v.count) }

    private static func percentile(_ v: [Double], _ q: Double) -> Double {
        guard !v.isEmpty else { return .nan }
        let s = v.sorted()
        let pos = q * Double(s.count - 1)
        let lo = Int(pos.rounded(.down)), hi = Int(pos.rounded(.up))
        return s[lo] + (s[hi] - s[lo]) * (pos - Double(lo))          // numpy's default (linear) interpolation
    }

    private static func fmt(_ x: Double, _ digits: Int) -> String {
        x.isNaN ? "" : String(format: "%.\(digits)f", x)
    }

    static func csv(_ s: String) -> String {
        s.contains(",") || s.contains("\"") ? "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : s
    }

    private static func append(_ lines: [String], header: String, to url: URL) throws {
        let text = lines.joined(separator: "\n") + "\n"
        if let handle = try? FileHandle(forWritingTo: url) {
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: Data(text.utf8))
        } else {
            try (header + "\n" + text).write(to: url, atomically: true, encoding: .utf8)
        }
    }

    static func thermalLabel() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    /// The hardware model, e.g. "iPhone18,1" (hw.machine; on a Mac hw.model, e.g. "Mac14,2").
    static func deviceModel() -> String {
        #if os(macOS)
        let key = "hw.model"
        #else
        let key = "hw.machine"
        #endif
        var size = 0
        sysctlbyname(key, nil, &size, nil, 0)
        var value = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname(key, &value, &size, nil, 0)
        return String(cString: value)
    }

    static let stampFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        return f
    }()
}
