import CoreGraphics
import CoreVideo
import CoreML
import Foundation

/// The video reference stretches RGB to a square using Pillow's 8-bit bicubic resize.
/// This deliberately does not share SAM's letterbox/longest-side preprocessing.
nonisolated enum FrameBankImage {
    struct Filter {
        let start: Int
        let weights: [Int64]
    }
    static func filters(from source: Int, to target: Int) -> [Filter] {
        let scale = Double(source) / Double(target), support = max(1, Double(source) / Double(target))
        func cubic(_ value: Double) -> Double {
            let x = abs(value)
            if x < 1 { return ((1.5 * x - 2.5) * x) * x + 1 }
            if x < 2 { return ((-0.5 * x + 2.5) * x - 4) * x + 2 }
            return 0
        }
        return (0..<target).map { i in
            let center = (Double(i) + 0.5) * scale
            let start = max(0, Int(center - 2 * support + 0.5))
            let end = min(source, Int(center + 2 * support + 0.5))
            let raw = (start..<end).map { cubic((Double($0) - center + 0.5) / support) }
            let sum = raw.reduce(0, +)
            return Filter(start: start, weights: raw.map {
                let w = $0 / sum * Double(1 << 22)
                return Int64(w < 0 ? w - 0.5 : w + 0.5)
            })
        }
    }

    static func normalizedRGB(_ rgb: [UInt8], width: Int, height: Int, optimizedResize: Bool = false, directInput: Bool = false) throws -> MLMultiArray {
        guard width > 0, height > 0, rgb.count == width * height * 3 else {
            throw FrameBankError.invalidTensor("RGB dimensions")
        }
        let side = 1024, fx = filters(from: width, to: 1024), fy = filters(from: height, to: 1024)
        func byte(_ sum: Int64) -> UInt8 { UInt8(clamping: sum >> 22) }
        func horizontal(_ input: [UInt8], rows: Int) -> [UInt8] {
            var out = [UInt8](repeating: 0, count: rows * side * 3)
            if optimizedResize {
                input.withUnsafeBufferPointer { source in
                    out.withUnsafeMutableBufferPointer { target in
                        let src = source.baseAddress!, dst = target.baseAddress!
                        for y in 0..<rows { for x in 0..<side {
                            let filter = fx[x]
                            var r: Int64 = 1 << 21, g: Int64 = 1 << 21, b: Int64 = 1 << 21
                            let base = (y * width + filter.start) * 3
                            for (k, weight) in filter.weights.enumerated() {
                                let i = base + k * 3
                                r += Int64(src[i]) * weight
                                g += Int64(src[i + 1]) * weight
                                b += Int64(src[i + 2]) * weight
                            }
                            let i = (y * side + x) * 3
                            dst[i] = byte(r); dst[i + 1] = byte(g); dst[i + 2] = byte(b)
                        } }
                    }
                }
                return out
            }
            for y in 0..<rows { for x in 0..<side { for c in 0..<3 {
                var sum: Int64 = 1 << 21
                for (k, weight) in fx[x].weights.enumerated() {
                    sum += Int64(input[(y * width + fx[x].start + k) * 3 + c]) * weight
                }
                out[(y * side + x) * 3 + c] = byte(sum)
            } } }
            return out
        }
        func vertical(_ input: [UInt8], columns: Int) -> [UInt8] {
            var out = [UInt8](repeating: 0, count: side * columns * 3)
            if optimizedResize {
                input.withUnsafeBufferPointer { source in
                    out.withUnsafeMutableBufferPointer { target in
                        let src = source.baseAddress!, dst = target.baseAddress!
                        for y in 0..<side {
                            let filter = fy[y]
                            for x in 0..<columns {
                                var r: Int64 = 1 << 21, g: Int64 = 1 << 21, b: Int64 = 1 << 21
                                let base = (filter.start * columns + x) * 3
                                for (k, weight) in filter.weights.enumerated() {
                                    let i = base + k * columns * 3
                                    r += Int64(src[i]) * weight
                                    g += Int64(src[i + 1]) * weight
                                    b += Int64(src[i + 2]) * weight
                                }
                                let i = (y * columns + x) * 3
                                dst[i] = byte(r); dst[i + 1] = byte(g); dst[i + 2] = byte(b)
                            }
                        }
                    }
                }
                return out
            }
            for y in 0..<side { for x in 0..<columns { for c in 0..<3 {
                var sum: Int64 = 1 << 21
                for (k, weight) in fy[y].weights.enumerated() {
                    sum += Int64(input[((fy[y].start + k) * columns + x) * 3 + c]) * weight
                }
                out[(y * columns + x) * 3 + c] = byte(sum)
            } } }
            return out
        }
        // Pillow 13 chooses pass order by size reduction. Intermediate 8-bit clipping
        // makes that order numerically significant (especially for portrait inputs).
        // https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
        let verticalFirst = height - side > 0 && height - side > (width - side) * 2
        let resized = verticalFirst
            ? horizontal(vertical(rgb, columns: width), rows: side)
            : vertical(horizontal(rgb, rows: height), columns: side)
        let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        if directInput {
            let input = try MLMultiArray(shape: [1, 3, side, side].map(NSNumber.init), dataType: .float32)
            let dst = input.dataPointer.assumingMemoryBound(to: Float.self)
            let strides = input.strides.map(\.intValue)
            resized.withUnsafeBufferPointer { source in
                let src = source.baseAddress!
                for c in 0..<3 {
                    for y in 0..<side {
                        let row = c * strides[1] + y * strides[2]
                        for x in 0..<side {
                            dst[row + x * strides[3]] = (Float(src[(y * side + x) * 3 + c]) / 255 - mean[c]) / std[c]
                        }
                    }
                }
            }
            return input
        }
        var out = [Float](repeating: 0, count: 3 * side * side)
        for i in 0..<(side * side) { for c in 0..<3 {
            out[c * side * side + i] = (Float(resized[i * 3 + c]) / 255 - mean[c]) / std[c]
        } }
        return try FrameBankTracker.array(out, shape: [1, 3, side, side])
    }

    static func prepare(_ buffer: CVPixelBuffer) throws -> MLMultiArray {
        guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA else {
            throw FrameBankError.invalidTensor("camera format (expected BGRA)")
        }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else {
            throw FrameBankError.invalidTensor("camera bytes")
        }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h { for x in 0..<w {
            let i = y * stride + x * 4, j = (y * w + x) * 3
            rgb[j] = base[i + 2]; rgb[j + 1] = base[i + 1]; rgb[j + 2] = base[i]
        } }
        return try normalizedRGB(rgb, width: w, height: h, optimizedResize: true, directInput: true)
    }

    /// Reference: bilinear (align_corners=false) on logits, then threshold, not vice versa.
    static func binaryMask(_ logits: [Float], width: Int, height: Int) -> [UInt8] {
        precondition(logits.count == 256 * 256 && width > 0 && height > 0)
        var bytes = [UInt8](repeating: 0, count: width * height)
        for y in 0..<height {
            let sy = max(0, (Float(y) + 0.5) * 256 / Float(height) - 0.5)
            let y0 = min(255, Int(sy)), y1 = min(255, y0 + 1), wy = sy - Float(y0)
            for x in 0..<width {
                let sx = max(0, (Float(x) + 0.5) * 256 / Float(width) - 0.5)
                let x0 = min(255, Int(sx)), x1 = min(255, x0 + 1), wx = sx - Float(x0)
                let a = logits[y0 * 256 + x0] * (1-wx) + logits[y0 * 256 + x1] * wx
                let b = logits[y1 * 256 + x0] * (1-wx) + logits[y1 * 256 + x1] * wx
                bytes[y * width + x] = a * (1-wy) + b * wy > 0 ? 255 : 0
            }
        }
        return bytes
    }

    static func overlay(_ logits: [Float], width: Int, height: Int) -> CGImage? {
        let mask = binaryMask(logits, width: width, height: height)
        var rgba = [UInt8](repeating: 0, count: mask.count * 4)
        for i in mask.indices where mask[i] != 0 {
            rgba[4*i] = 0; rgba[4*i+1] = 100; rgba[4*i+2] = 35; rgba[4*i+3] = 100
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
