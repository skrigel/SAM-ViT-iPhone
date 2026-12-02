import AVFoundation
import CoreML
import SwiftUI

/// The measurement screen: live camera with the mask overlaid, drag a box (or tap) to prompt.
/// Only a one-line readout rides on top of the camera — the full numbers live in `MetricsView`
/// and the knobs in `ParamsView`, so this screen stays usable while you're aiming at something.
struct RunView: View {
    let model: RunModel
    @State private var dragStart: CGPoint?
    @State private var dragNow: CGPoint?
    @State private var showingExport = false

    var body: some View {
        GeometryReader { geo in
            let fit = model.displayedFrameRect(in: geo.size)
            ZStack {
                CameraPreview(session: model.camera.session)

                if let mask = model.mask, let fit {
                    Image(decorative: mask, scale: 1)
                        .resizable()
                        .interpolation(.none)
                        .frame(width: fit.width, height: fit.height)
                        .position(x: fit.midX, y: fit.midY)
                        .allowsHitTesting(false)
                }

                if let a = dragStart, let b = dragNow {
                    Path { $0.addRect(Self.rect(a, b)) }
                        .stroke(.yellow, lineWidth: 2)
                        .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .gesture(promptGesture(fit: fit))
        }
        .ignoresSafeArea()
        // The camera fills the screen, so both overlays have to add the safe area back
        // themselves — the bottom one now clears a tab bar as well as the home indicator.
        .overlay(alignment: .top) {
            hud
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial, in: .capsule)
                .padding()
                .safeAreaPadding(.top)
        }
        .overlay(alignment: .bottom) {
            HStack(spacing: 16) {
                Button(model.isRunning ? "Stop" : "Start") {
                    Task { await model.toggle() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.isStarting)

                if model.isRunning {
                    Button(model.isRecording ? "● \(model.recordedFrames)" : "Record") {
                        model.toggleRecording()
                    }
                    .buttonStyle(.bordered)
                    .tint(model.isRecording ? .red : nil)
                }

                if model.hasPrompt {
                    Button("Clear") { model.setPrompt(nil) }
                        .buttonStyle(.bordered)
                }

                Button {
                    showingExport = true
                } label: {
                    Image(systemName: "square.and.arrow.up")
                }
                .buttonStyle(.bordered)
            }
            .controlSize(.large)
            .padding(.bottom, 16)
            .safeAreaPadding(.bottom)
        }
        .sheet(isPresented: $showingExport) {
            TelemetryExportView()
        }
    }

    // MARK: Prompting

    /// Drag = box. Tap = default-size box around the tap. View points -> frame pixels.
    private func promptGesture(fit: CGRect?) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                dragStart = value.startLocation
                dragNow = value.location
            }
            .onEnded { value in
                defer { dragStart = nil; dragNow = nil }
                guard model.isRunning, let fit, let frame = model.frameSize else { return }

                var rect = Self.rect(value.startLocation, value.location)
                if rect.width < 12 || rect.height < 12 {
                    rect = CGRect(x: value.location.x - 60, y: value.location.y - 60, width: 120, height: 120)
                }
                let s = frame.width / fit.width
                let inFrame = CGRect(x: (rect.minX - fit.minX) * s, y: (rect.minY - fit.minY) * s,
                                     width: rect.width * s, height: rect.height * s)
                    .intersection(CGRect(origin: .zero, size: frame))
                model.setPrompt(inFrame.isNull || inFrame.isEmpty ? nil : inFrame)
            }
    }

    private static func rect(_ a: CGPoint, _ b: CGPoint) -> CGRect {
        CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y))
    }

    // MARK: HUD

    /// One line, because anything taller competes with the thing you're trying to aim at.
    /// Errors and the first-prompt hint still surface here: they're the two states where
    /// making someone switch tabs to find out what's wrong would be the wrong trade.
    private var hud: some View {
        VStack(spacing: 4) {
            Text(model.hudText)

            if model.isRunning && !model.hasPrompt {
                Text("Drag a box around an object").foregroundStyle(.secondary)
            }
            if let error = model.errorText {
                Text(error).foregroundStyle(.red)
            }
        }
        .font(.system(.footnote, design: .monospaced))
        .multilineTextAlignment(.center)
    }
}

// MARK: - State

@MainActor
@Observable
final class RunModel {
    let camera = CameraSource()

    private(set) var isRunning = false
    private(set) var isStarting = false
    private var captureRequest: UInt64 = 0
    private(set) var hasPrompt = false
    private(set) var modelName = "—"
    private(set) var mask: CGImage?
    private(set) var frameSize: CGSize?
    private(set) var encodeMS: Double = 0
    private(set) var decodeMS: Double = 0
    private(set) var iou: Float = 0
    private(set) var fps: Double = 0
    private(set) var droppedFrames = 0
    private(set) var thermal = ProcessInfo.processInfo.thermalState
    private(set) var errorText: String?

    var trackingMode: TrackingMode = .baseline {
        didSet {
            guard oldValue != trackingMode else { return }
            if isRecording { stopRecording() }
            _ = worker?.setMode(trackingMode)
            setPrompt(nil)
        }
    }
    private(set) var memoryAttentionMS: Double = 0
    private(set) var memoryEncoderMS: Double = 0
    private(set) var bankFrames = 0
    private(set) var presenceLogit: Float?

    // Stride experiment state.
    private(set) var strideLabel = "stride 1"
    private(set) var encodeHzTarget: Double = 0
    private(set) var encodeHzRealized: Double = 0
    private(set) var realizedStride: Double = 0

    private(set) var motionValue: Double = 0
    private(set) var motionMS: Double = 0

    /// The knob. Free to change mid-run; takes effect on the next frame.
    var strideSpec: StrideSpec = .every(1) {
        didSet { reconfigure() }
    }
    /// Nominal camera rate. Stride converts against this, so it has to match what the
    /// session is actually configured for.
    var cameraHz: Double = 30 {
        didSet {
            camera.setFrameRate(Int(cameraHz))
            reconfigure()
        }
    }
    /// Which signal drives the adaptive controller. Inert under a fixed `.every` stride.
    var motionSource: MotionSource = .box {
        didSet { reconfigure(replaceDetector: true) }
    }
    var motionParams = MotionParams() {
        didSet { reconfigure(replaceDetector: true) }
    }

    /// Scene label for the CSV. The one variable the app can't measure, so it has to be typed.
    var scene = ""

    private func reconfigure(replaceDetector: Bool = false) {
        worker?.configure(stride: strideSpec, cameraHz: cameraHz,
                          motion: replaceDetector ? motionSource : nil,
                          motionParams: motionParams)
        // A config change mid-recording would silently mix two configs into one run.
        if isRecording { restartRecording() }
    }

    // MARK: Telemetry

    private(set) var isRecording = false
    private(set) var lastSummary: RunSummary?
    private(set) var recordedFrames = 0
    private let monitor = DeviceMonitor()
    private var segmenter: Segmenter?
    private var runStart: CFTimeInterval = 0
    private var frameIndex = 0

    private var worker: FrameWorker?
    private var didPrepare = false
    private var lastFrameTime: CFTimeInterval = 0

    var config: RunConfig {
        RunConfig(encoderModel: trackingMode.isFrameBank ? "FrameBank-FP32" : modelName,
                  encoderUnits: trackingMode == .frameBank ? "cpuOnly" : "cpuAndGPU",
                  decoderUnits: trackingMode.isFrameBank ? "cpuOnly" : "cpuAndGPU",
                  stride: trackingMode.isFrameBank ? .every(1) : strideSpec,
                  motionSource: trackingMode.isFrameBank ? .none : motionSource,
                  motionParams: motionParams, cameraHz: cameraHz, scene: scene)
    }

    func toggleRecording() {
        isRecording ? stopRecording() : startRecording()
    }

    private func startRecording() {
        TelemetryLog.shared.start(config: config)
        runStart = CACurrentMediaTime()
        frameIndex = 0
        recordedFrames = 0
        isRecording = true
    }

    private func stopRecording() {
        isRecording = false
        lastSummary = TelemetryLog.shared.stop(loadMS: trackingMode.isFrameBank ? 0 : (segmenter?.loadMS ?? 0),
                                               firstPredictMS: trackingMode.isFrameBank ? 0 : (segmenter?.firstPredictMS ?? 0))
    }

    private func restartRecording() {
        stopRecording()
        startRecording()
    }

    var encodeText: String { encodeMS > 0 ? String(format: "%.1f ms", encodeMS) : "—" }
    var decodeText: String { decodeMS > 0 ? String(format: "%.1f ms", decodeMS) : "—" }
    var fpsText: String { fps > 0 ? String(format: "%.1f", fps) : "—" }
    var iouText: String { trackingMode == .baseline && hasPrompt && iou > 0 ? String(format: "%.2f", iou) : "—" }

    /// Target vs realized. When they diverge you're thermally limited — the gap is a result.
    var encodeRateText: String {
        guard encodeHzTarget > 0 else { return "—" }
        let target = String(format: "%.1f Hz target", encodeHzTarget)
        guard encodeHzRealized > 0 else { return target }
        return target + String(format: " / %.1f Hz realized", encodeHzRealized)
    }

    /// Realized rate back on the stride axis, so adaptive runs compare to the fixed points.
    var realizedStrideText: String {
        realizedStride > 0 ? String(format: "%.2f×", realizedStride) : "—"
    }

    /// One-line verdict for the run that just finished, so a sweep can be read off the
    /// screen without exporting. Encoder p50 is the number; contention ratio says whether
    /// to trust it (near 1.0 = quiet device; the PDF switches accelerator above 1.8×).
    var summaryText: String? {
        guard let s = lastSummary else { return nil }
        if s.configID.hasPrefix("FrameBank-FP32|") {
            return String(format: "frame bank · enc %.1f ms · total %.1f ms · %.1f Hz",
                          s.encoder.p50, s.total.p50, s.realizedHz)
        }
        return String(format: "enc %.1f/%.1f/%.1f  iou %.2f  %.1f Hz (%.2f×)  cont %.2f",
                      s.encoder.p50, s.encoder.p90, s.encoder.p99,
                      s.meanIoU, s.realizedHz, s.realizedStride, s.contentionRatio)
    }

    /// The camera-overlay line. Latency, throughput, the stride actually in force, and
    /// thermal — the four that change what you'd do next while still holding the phone.
    var hudText: String {
        let stride = realizedStride > 0 ? String(format: "%.2f×", realizedStride) : strideSpec.label
        if trackingMode.isFrameBank { return "frame bank \(trackingMode == .frameBankGPU ? "GPU" : "CPU") · enc \(encodeText) · \(fpsText) fps · \(thermalText)" }
        return "enc \(encodeText) · \(fpsText) fps · \(stride) · \(thermalText)"
    }

    /// Reading plus what it cost to take. The cost belongs on screen because a detector
    /// that runs on the frame queue perturbs the latency it's meant to manage.
    var motionText: String {
        guard trackingMode == .baseline, motionSource != .none else { return "off" }
        let value = String(format: "%.3f", motionValue)
        return motionMS > 0.05 ? value + String(format: " (%.1f ms)", motionMS) : value
    }

    var thermalText: String {
        switch thermal {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    /// .task re-runs when the tab reappears; only set up once.
    func prepare() async {
        guard !didPrepare else { return }
        didPrepare = true
        observeThermalState()

        monitor.start()

        do {
            let segmenter = Segmenter()
            // Decoder on the GPU: with .all it can land on the Neural Engine, whose fp16 masks come out
            // speckled and leak onto the background (video_eval/EXPERIMENTS.md, section 0).
            // Pass encoderURL: to try an encoder variant from Documents.
            try await segmenter.load(decoderUnits: .cpuAndGPU)
            modelName = segmenter.encoderName
            self.segmenter = segmenter

            let worker = FrameWorker(segmenter: segmenter)
            worker.publish = { @Sendable [weak self] result in
                // Bind before the Task: a `weak self` capture is a var, and referencing a
                // captured var from concurrently-executing code is an error in Swift 6.
                guard let self else { return }
                Task { @MainActor in self.apply(result) }
            }
            worker.setMode(trackingMode)
            worker.attach(to: camera)
            worker.configure(stride: strideSpec, cameraHz: cameraHz)
            self.worker = worker
        } catch {
            errorText = error.localizedDescription
        }
    }

    func toggle() async {
        guard !isStarting else { return }
        captureRequest &+= 1
        let request = captureRequest
        if isRunning {
            if isRecording { stopRecording() }
            setPrompt(nil)
            camera.stop()
            isRunning = false
        } else {
            guard worker != nil else { errorText = errorText ?? "Models not loaded."; return }
            isStarting = true
            defer { isStarting = false }
            do {
                setPrompt(nil)
                fps = 0
                lastFrameTime = 0
                try await camera.start()
                guard request == captureRequest else { camera.stop(); return }
                isRunning = true
            } catch {
                errorText = error.localizedDescription
            }
        }
    }

    func suspend() {
        captureRequest &+= 1
        if isRecording { stopRecording() }
        setPrompt(nil)
        camera.stop()
        isRunning = false
    }

    func setPrompt(_ rect: CGRect?) {
        worker?.setPrompt(rect)
        hasPrompt = rect != nil
        mask = nil; iou = 0; presenceLogit = nil
        errorText = nil
        encodeMS = 0; decodeMS = 0
        memoryAttentionMS = 0; memoryEncoderMS = 0; bankFrames = 0
    }

    /// Where the frame lands on screen under the preview layer's .resizeAspectFill.
    func displayedFrameRect(in container: CGSize) -> CGRect? {
        guard let frameSize, frameSize.width > 0, frameSize.height > 0 else { return nil }
        let scale = max(container.width / frameSize.width, container.height / frameSize.height)
        let width = frameSize.width * scale
        let height = frameSize.height * scale
        return CGRect(x: (container.width - width) / 2, y: (container.height - height) / 2,
                      width: width, height: height)
    }

    private func apply(_ result: FrameResult) {
        guard isRunning, worker?.isCurrent(result.generation) == true else { return }
        if result.error != nil && trackingMode.isFrameBank { hasPrompt = false; mask = nil }
        presenceLogit = result.presenceLogit
        memoryAttentionMS = result.memoryAttentionMS
        memoryEncoderMS = result.memoryEncoderMS
        bankFrames = result.bankFrames
        if lastFrameTime > 0, result.timestamp > lastFrameTime {
            let instant = 1 / (result.timestamp - lastFrameTime)
            fps = fps == 0 ? instant : fps * 0.9 + instant * 0.1
        }
        lastFrameTime = result.timestamp

        frameSize = result.frameSize
        droppedFrames = result.dropped
        if let error = result.error { errorText = error }

        if result.error != nil && !hasPrompt { record(result) }
        guard hasPrompt else { return }   // ignore results from before a Clear
        mask = result.mask

        strideLabel = result.strideLabel
        encodeHzTarget = result.encodeHzTarget
        encodeHzRealized = result.encodeHzRealized
        realizedStride = result.realizedStride
        motionValue = result.motion
        motionMS = motionMS == 0 ? result.motionMS : motionMS * 0.9 + result.motionMS * 0.1

        // Decode and IoU must be sampled on *every* frame. Gating them on `result.encoded`
        // would only ever sample the frames where the embedding is freshest, which is
        // exactly the bias that makes a high stride look free.
        decodeMS = decodeMS == 0 ? result.decodeMS : decodeMS * 0.9 + result.decodeMS * 0.1
        iou = result.iou

        if result.encoded {
            // Plain exponential smoothing; good enough to read off the screen.
            encodeMS = encodeMS == 0 ? result.encodeMS : encodeMS * 0.9 + result.encodeMS * 0.1
        }

        record(result)
    }

    /// One CSV row per frame. Timestamps come off `FrameResult`, which was stamped on the
    /// frame queue, so the hop to the main actor costs nothing in accuracy.
    private func record(_ result: FrameResult) {
        guard isRecording else { return }
        frameIndex += 1
        recordedFrames = frameIndex

        var row = FrameRow()
        row.frame = frameIndex
        row.t = result.timestamp - runStart
        row.encoded = result.encoded
        row.preprocessMS = result.preprocessMS
        row.encoderMS = result.encoderMS
        row.decoderMS = result.decoderMS
        row.maskBoxMS = result.maskBoxMS
        row.totalMS = result.totalMS
        row.iou = result.iou
        row.presenceLogit = result.presenceLogit
        row.memoryAttentionMS = result.memoryAttentionMS
        row.memoryEncoderMS = result.memoryEncoderMS
        row.bankFrames = result.bankFrames
        row.motion = result.motion
        row.motionMS = result.motionMS
        row.encodeHzTarget = result.encodeHzTarget
        row.encodeHzRealized = result.encodeHzRealized
        row.realizedStride = result.realizedStride
        row.dropped = result.dropped
        row.fps = fps
        row.device = monitor.current
        row.error = result.error
        TelemetryLog.shared.record(row)
    }

    /// @Observable can't see ProcessInfo, so mirror the thermal state into a property.
    private func observeThermalState() {
        Task { [weak self] in
            for await _ in NotificationCenter.default.notifications(named: ProcessInfo.thermalStateDidChangeNotification) {
                self?.thermal = ProcessInfo.processInfo.thermalState
                // Into Points of Interest as well: a throttle event has to be visible on the
                // same timeline as the power lanes to be worth anything.
                if let label = self?.thermalText { Signposts.thermalChanged(to: label) }
            }
        }
    }
}

// MARK: - Preview layer

#if canImport(UIKit)
import UIKit

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}
#else
/// The measurement target is iOS; on Mac the numbers still read, there's just no preview.
struct CameraPreview: View {
    let session: AVCaptureSession
    var body: some View { Color.black }
}
#endif
