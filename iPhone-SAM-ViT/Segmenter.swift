import CoreImage
import CoreML
import CoreVideo
import QuartzCore
import os

/// Signpost intervals (`load`, `encoder`, `decoder`) show up on the same Instruments
/// timeline as the Core ML template's own prediction events, which is how you line up
/// "our encoder call" against "what Core ML actually did and on which unit".
let pipelineSignposter = OSSignposter(subsystem: "iPhone-SAM-ViT", category: "pipeline")

/// EfficientViT-SAM: letterbox -> encoder (expensive, cache the embedding) -> prompt decoder (cheap).
///
/// Model contract (from the conversion, see the old SamModels.swift notes):
///   SAMImageEncoder   in:  `image` 512×512, letterboxed: long side 512, top-left, pad RGB (124,116,104).
///                          Normalization is baked into the model.
///                     out: `image_embeddings` 1×256×64×64
///   SAMPromptDecoder  in:  `image_embeddings`, `point_coords` 1×2×2 (in the 1024 prompt frame),
///                          `point_labels` 1×2
///                     out: `masks` 1×4×256×256 logits, `iou_predictions` 1×4
final class Segmenter: @unchecked Sendable {

    struct Decoded {
        /// Translucent mask covering exactly the frame; stretch it over the displayed frame.
        let mask: CGImage?
        /// Bounding box of the mask in frame pixels (`.zero` if the mask is empty).
        let box: CGRect
        let iou: Float
        /// The decoder prediction alone.
        let decoderMS: Double
        /// Thresholding the logits, tinting the mask and finding its bbox — CPU work,
        /// broken out because the PDF reports it as its own `Mask→box` column.
        let maskBoxMS: Double
        /// The object's appearance: mean embedding vector over the mask, unit length.
        /// `nil` if the mask covers no embedding cell. Used to re-identify the object.
        let fingerprint: [Float]?

        var decodeMS: Double { decoderMS + maskBoxMS }
    }

    /// Split so letterboxing can be told apart from the model, as in the PDF's per-stage table
    /// (preprocess ran 0.6–0.9 ms there against 9 ms for the L0 encoder).
    struct EncodeTiming {
        let preprocessMS: Double
        let encoderMS: Double
        var totalMS: Double { preprocessMS + encoderMS }
    }

    static let inputSide = 512
    static let promptSide: CGFloat = 1024

    private(set) var encoderName = "—"
    private var encoder: SAMImageEncoder?
    private var decoder: SAMPromptDecoderFixed?

    private let ci = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
    private var inputBuffer: CVPixelBuffer?   // reused 512×512 BGRA buffer

    private var embedding: MLMultiArray?
    private var frameSize: CGSize = .zero
    private var promptScale: CGFloat = 1      // 1024-prompt-frame px per frame px

    /// False until the first successful encode. `decode` throws without one, so the
    /// stride policy has to force an encode on the first frame after a prompt is set.
    var hasEmbedding: Bool { embedding != nil }

    // Cold start, matching the PDF's compile / load / first-predict / steady table.
    // Compile isn't measured here: Xcode compiles .mlpackage → .mlmodelc at build time,
    // so the app never pays it.
    private(set) var loadMS: Double = 0
 
    private(set) var firstPredictMS: Double = 0

    // MARK: - Loading

    func load(
        encoderUnits: MLComputeUnits = .cpuAndGPU,
        decoderUnits: MLComputeUnits = .all,
        encoderURL: URL? = nil
    ) async throws {
        let state = pipelineSignposter.beginInterval("load")
        let loadStart = CACurrentMediaTime()
        defer {
            loadMS = (CACurrentMediaTime() - loadStart) * 1000
            pipelineSignposter.endInterval("load", state)
        }

        let encoderConfig = MLModelConfiguration()
        encoderConfig.computeUnits = encoderUnits
        let decoderConfig = MLModelConfiguration()
        decoderConfig.computeUnits = decoderUnits

        if let encoderURL {
            let compiled = encoderURL.pathExtension == "mlmodelc"
                ? encoderURL
                : try await MLModel.compileModel(at: encoderURL)
            encoder = try SAMImageEncoder(contentsOf: compiled, configuration: encoderConfig)
            encoderName = encoderURL.deletingPathExtension().lastPathComponent
        } else {
            encoder = try await SAMImageEncoder.load(configuration: encoderConfig)
            encoderName = "SAMImageEncoder"
        }
        decoder = try await SAMPromptDecoderFixed.load(configuration: decoderConfig)

        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary
        CVPixelBufferCreate(nil, Self.inputSide, Self.inputSide, kCVPixelFormatType_32BGRA, attributes, &buffer)
        guard let buffer else { throw SegmenterError.bufferAllocation }
        inputBuffer = buffer
    }

    // MARK: - Encode (expensive; encoder stride skips this)

    /// Letterboxes the frame, runs the encoder, caches the embedding.
    @discardableResult
    func encode(_ frame: CVPixelBuffer) throws -> EncodeTiming {
        guard let encoder, let inputBuffer else { throw SegmenterError.notLoaded }
        let start = CACurrentMediaTime()

        let width = CGFloat(CVPixelBufferGetWidth(frame))
        let height = CGFloat(CVPixelBufferGetHeight(frame))
        let side = CGFloat(Self.inputSide)
        let scale = side / max(width, height)
        let scaledHeight = (height * scale).rounded()

        frameSize = CGSize(width: width, height: height)
        promptScale = Self.promptSide / max(width, height)

        let canvas = CGRect(x: 0, y: 0, width: side, height: side)
        let pad = CIImage(color: CIColor(red: 124 / 255, green: 116 / 255, blue: 104 / 255)).cropped(to: canvas)
        // Core Image's origin is bottom-left, so shift up to land the image at the top-left.
        let letterboxed = CIImage(cvPixelBuffer: frame)
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            .transformed(by: CGAffineTransform(translationX: 0, y: side - scaledHeight))
            .cropped(to: canvas)
            .composited(over: pad)
        ci.render(letterboxed, to: inputBuffer, bounds: canvas, colorSpace: nil)

        let preprocessEnd = CACurrentMediaTime()

        let state = pipelineSignposter.beginInterval("encoder")
        embedding = try encoder.prediction(input: SAMImageEncoderInput(image: inputBuffer)).image_embeddings
        pipelineSignposter.endInterval("encoder", state)

        let end = CACurrentMediaTime()
        let timing = EncodeTiming(preprocessMS: (preprocessEnd - start) * 1000,
                                  encoderMS: (end - preprocessEnd) * 1000)
        if firstPredictMS == 0 { firstPredictMS = timing.encoderMS }
        return timing
    }

    // MARK: - Decode (cheap; runs on the cached embedding)

    /// `box` in frame pixels. Sent as a SAM box prompt: two corners, labels 2 and 3.
    /// Verify once in Python that the converted decoder handles box labels like stock SAM.
    func decode(box: CGRect) throws -> Decoded {
        guard let decoder, let embedding else { throw SegmenterError.notEncoded }
        let start = CACurrentMediaTime()

        // Match whatever the loaded decoder declares: the fixed-shape variant is fp16,
        // the original is fp32. Building the arrays wrong costs a per-frame conversion
        // at best and a dtype mismatch at worst.
        let promptType = decoder.model.modelDescription
            .inputDescriptionsByName["point_coords"]?
            .multiArrayConstraint?.dataType ?? .float32

        let coords = try MLMultiArray(shape: [1, 2, 2], dataType: promptType)
        let corners = [box.minX, box.minY, box.maxX, box.maxY].map { Float($0 * promptScale) }
        for (i, value) in corners.enumerated() { coords[i] = NSNumber(value: value) }
        let labels = try MLMultiArray(shape: [1, 2], dataType: promptType)
        labels[0] = 2
        labels[1] = 3

        let state = pipelineSignposter.beginInterval("decoder")
        let out = try decoder.prediction(image_embeddings: embedding, point_coords: coords, point_labels: labels)
        pipelineSignposter.endInterval("decoder", state)
        let predictEnd = CACurrentMediaTime()

        let masks = out.masks
        let ious = out.iou_predictions

        // Highest predicted IoU wins.
        var best = 0
        var bestIoU = -Float.infinity
        for k in 0..<masks.shape[1].intValue {
            let value = ious[[0, NSNumber(value: k)]].floatValue
            if value > bestIoU { bestIoU = value; best = k }
        }

        let (image, maskBox) = Self.render(masks: masks, index: best, frameSize: frameSize, promptScale: promptScale)
        let fingerprint = Self.fingerprint(embedding: embedding, masks: masks, index: best)
        return Decoded(mask: image, box: maskBox, iou: bestIoU,
                       decoderMS: (predictEnd - start) * 1000,
                       maskBoxMS: (CACurrentMediaTime() - predictEnd) * 1000,
                       fingerprint: fingerprint)
    }

    // MARK: - Appearance (re-identification)

    /// Calls `body` with each embedding channel as a 64×64 Float array, whatever the stored dtype.
    private static func withChannels(_ embedding: MLMultiArray, _ body: (_ channels: Int, _ side: Int,
                                                                        _ value: (Int, Int, Int) -> Float) -> Void) {
        let channels = embedding.shape[1].intValue, side = embedding.shape[3].intValue
        let s = embedding.strides.map(\.intValue)
        switch embedding.dataType {
        case .float16:
            embedding.withUnsafeBufferPointer(ofType: Float16.self) { p in
                body(channels, side) { c, y, x in Float(p[c * s[1] + y * s[2] + x * s[3]]) }
            }
        case .float32:
            embedding.withUnsafeBufferPointer(ofType: Float.self) { p in
                body(channels, side) { c, y, x in p[c * s[1] + y * s[2] + x * s[3]] }
            }
        default:
            body(channels, side) { c, y, x in
                embedding[[0, NSNumber(value: c), NSNumber(value: y), NSNumber(value: x)]].floatValue
            }
        }
    }

    /// Mean embedding vector over the cells at least half covered by the chosen mask (logit > 0).
    private static func fingerprint(embedding: MLMultiArray, masks: MLMultiArray, index: Int) -> [Float]? {
        let maskSide = masks.shape[3].intValue                 // 256
        let gridSide = embedding.shape[3].intValue             // 64
        let ms = masks.strides.map(\.intValue)
        let covered: [(Int, Int)]
        switch masks.dataType {
        case .float16:
            covered = masks.withUnsafeBufferPointer(ofType: Float16.self) { p in
                coveredCells(maskSide: maskSide, gridSide: gridSide) { y, x in
                    Float(p[index * ms[1] + y * ms[2] + x * ms[3]])
                }
            }
        case .float32:
            covered = masks.withUnsafeBufferPointer(ofType: Float.self) { p in
                coveredCells(maskSide: maskSide, gridSide: gridSide) { y, x in
                    p[index * ms[1] + y * ms[2] + x * ms[3]]
                }
            }
        default:
            covered = coveredCells(maskSide: maskSide, gridSide: gridSide) { y, x in
                masks[[0, NSNumber(value: index), NSNumber(value: y), NSNumber(value: x)]].floatValue
            }
        }
        guard !covered.isEmpty else { return nil }

        var f: [Float] = []
        withChannels(embedding) { channels, _, value in
            f = (0..<channels).map { c in
                covered.reduce(Float(0)) { $0 + value(c, $1.0, $1.1) } / Float(covered.count)
            }
        }
        return normalized(f)
    }

    private static func coveredCells(maskSide: Int, gridSide: Int, _ maskAt: (Int, Int) -> Float) -> [(Int, Int)] {
        let k = maskSide / gridSide                            // 4 mask pixels per embedding cell
        var cells: [(Int, Int)] = []
        for gy in 0..<gridSide {
            for gx in 0..<gridSide {
                var on = 0
                for y in (gy * k)..<(gy * k + k) { for x in (gx * k)..<(gx * k + k) where maskAt(y, x) > 0 { on += 1 } }
                if on * 2 > k * k { cells.append((gy, gx)) }
            }
        }
        return cells
    }

    private static func normalized(_ v: [Float]) -> [Float] {
        let n = v.reduce(0) { $0 + $1 * $1 }.squareRoot() + 1e-6
        return v.map { $0 / n }
    }

    /// A box of `size` (frame pixels) centred on the embedding cell that looks most like `reference`,
    /// searching only cells inside the real image (not the letterbox padding). Uses the cached embedding.
    func searchBox(reference: [Float], size: CGSize) -> CGRect? {
        guard let embedding else { return nil }
        var best = (score: -Float.infinity, y: 0, x: 0)
        let side = embedding.shape[3].intValue
        let cell = Self.promptSide / CGFloat(side) / promptScale  // frame pixels per cell
        let rows = min(side, Int((frameSize.height / cell).rounded(.up)))
        let cols = min(side, Int((frameSize.width / cell).rounded(.up)))
        Self.withChannels(embedding) { channels, _, value in
            for y in 0..<rows {
                for x in 0..<cols {
                    var dot: Float = 0, norm: Float = 0
                    for c in 0..<channels {
                        let v = value(c, y, x)
                        dot += v * reference[c]
                        norm += v * v
                    }
                    let score = dot / (norm.squareRoot() + 1e-6)
                    if score > best.score { best = (score, y, x) }
                }
            }
        }
        let center = CGPoint(x: (CGFloat(best.x) + 0.5) * cell, y: (CGFloat(best.y) + 0.5) * cell)
        let box = CGRect(x: center.x - size.width / 2, y: center.y - size.height / 2,
                         width: size.width, height: size.height)
            .intersection(CGRect(origin: .zero, size: frameSize))
        return box.isNull || box.isEmpty ? nil : box
    }

    /// Crops the low-res logits to the unpadded region, thresholds at 0, returns a tinted image
    /// plus the mask's bounding box in frame pixels.
    private static func render(
        masks: MLMultiArray, index: Int, frameSize: CGSize, promptScale: CGFloat
    ) -> (CGImage?, CGRect) {
        let maskSide = masks.shape[3].intValue                     // 256, covers the padded 1024 frame
        let maskPerPrompt = CGFloat(maskSide) / promptSide
        let width = max(1, min(maskSide, Int((frameSize.width * promptScale * maskPerPrompt).rounded())))
        let height = max(1, min(maskSide, Int((frameSize.height * promptScale * maskPerPrompt).rounded())))

        // Pull the chosen mask's logits out once, whatever the output dtype.
        let strides = masks.strides.map(\.intValue)
        var logits = [Float](repeating: 0, count: width * height)
        func offset(_ y: Int, _ x: Int) -> Int { index * strides[1] + y * strides[2] + x * strides[3] }

        switch masks.dataType {
        case .float32:
            masks.withUnsafeBufferPointer(ofType: Float.self) { p in
                for y in 0..<height { for x in 0..<width { logits[y * width + x] = p[offset(y, x)] } }
            }
        case .float16:
            masks.withUnsafeBufferPointer(ofType: Float16.self) { p in
                for y in 0..<height { for x in 0..<width { logits[y * width + x] = Float(p[offset(y, x)]) } }
            }
        default:
            for y in 0..<height {
                for x in 0..<width {
                    logits[y * width + x] = masks[[0, NSNumber(value: index), NSNumber(value: y), NSNumber(value: x)]].floatValue
                }
            }
        }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        var minX = width, minY = height, maxX = -1, maxY = -1
        for y in 0..<height {
            for x in 0..<width where logits[y * width + x] > 0 {
                let i = (y * width + x) * 4
                rgba[i] = 0; rgba[i + 1] = 60; rgba[i + 2] = 120; rgba[i + 3] = 120   // premultiplied blue
                minX = min(minX, x); maxX = max(maxX, x)
                minY = min(minY, y); maxY = max(maxY, y)
            }
        }

        let framePerMask = 1 / (maskPerPrompt * promptScale)
        let box = maxX < 0 ? CGRect.zero : CGRect(
            x: CGFloat(minX) * framePerMask, y: CGFloat(minY) * framePerMask,
            width: CGFloat(maxX - minX + 1) * framePerMask, height: CGFloat(maxY - minY + 1) * framePerMask
        )

        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return (nil, box) }
        let image = CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )
        return (image, box)
    }
}

enum SegmenterError: LocalizedError {
    case notLoaded
    case notEncoded
    case bufferAllocation

    var errorDescription: String? {
        switch self {
        case .notLoaded: "Models not loaded."
        case .notEncoded: "Decode called before any frame was encoded."
        case .bufferAllocation: "Couldn't allocate the 512×512 input buffer."
        }
    }
}
