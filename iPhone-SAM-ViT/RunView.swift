import AVFoundation
import SwiftUI

/// The measurement screen: live camera with the mask overlaid, drag a box (or tap) to prompt,
/// and the numbers that matter — encode/decode latency, FPS, drops, IoU, thermal state.
struct RunView: View {
    @State private var model = RunModel()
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
        .overlay(alignment: .top) {
            stats
                .padding()
                .background(.ultraThinMaterial, in: .rect(cornerRadius: 16))
                .padding()
        }
        .overlay(alignment: .bottom) {
            VStack(spacing: 10) {
                if model.isRunning {
                    TextField("scene label (e.g. handheld-pan-mug)", text: $model.scene)
                        .textFieldStyle(.roundedBorder)
                        .autocorrectionDisabled()
                        .font(.system(.footnote, design: .monospaced))
                        .frame(maxWidth: 320)
                }

                HStack(spacing: 16) {
                    Button(model.isRunning ? "Stop" : "Start") {
                        Task { await model.toggle() }
                    }
                    .buttonStyle(.borderedProminent)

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
            }
            .padding(.bottom, 40)
        }
        .sheet(isPresented: $showingExport) {
            TelemetryExportView()
        }
        .task { await model.prepare() }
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

    // MARK: Stats

    private var stats: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
            row("Model", model.modelName)
            row("Encode", model.encodeText)
            row("Decode", model.decodeText)
            row("FPS", model.fpsText)
            row("Dropped", "\(model.droppedFrames)")
            row("IoU (pred)", model.iouText)
            row("Encode rate", model.encodeRateText)
            row("Realized", model.realizedStrideText)
            row("Thermal", model.thermalText)
            row("Motion", model.motionText)
            GridRow {
                Text("Stride").foregroundStyle(.secondary)
                Picker("Stride", selection: $model.strideSpec) {
                    ForEach(StrideSpec.allCases, id: \.self) { spec in
                        Text(spec.label).tag(spec)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }
            GridRow {
                Text("Signal").foregroundStyle(.secondary)
                Picker("Signal", selection: $model.motionSource) {
                    ForEach(MotionSource.allCases, id: \.self) { source in
                        Text(source.label).tag(source)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }
            if model.isRunning && !model.hasPrompt {
                GridRow {
                    Text("Hint").foregroundStyle(.secondary)
                    Text("Drag a box around an object")
                }
            }
            if let summary = model.summaryText {
                GridRow {
                    Text("Last run").foregroundStyle(.secondary)
                    Text(summary).foregroundStyle(.green)
                }
            }
            if let error = model.errorText {
                GridRow {
                    Text("Error").foregroundStyle(.secondary)
                    Text(error).foregroundStyle(.red)
                }
            }
        }
        .font(.system(.footnote, design: .monospaced))
    }

    private func row(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary)
            Text(value)
        }
    }
}

// MARK: - State

@MainActor
@Observable
final class RunModel {
    let camera = CameraSource()

    private(set) var isRunning = false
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
        RunConfig(encoderModel: modelName,
                  encoderUnits: "cpuAndGPU", decoderUnits: "all",
                  stride: strideSpec, motionSource: motionSource,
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
        lastSummary = TelemetryLog.shared.stop(loadMS: segmenter?.loadMS ?? 0,
                                               firstPredictMS: segmenter?.firstPredictMS ?? 0)
    }

    private func restartRecording() {
        stopRecording()
        startRecording()
    }

    var encodeText: String { encodeMS > 0 ? String(format: "%.1f ms", encodeMS) : "—" }
    var decodeText: String { decodeMS > 0 ? String(format: "%.1f ms", decodeMS) : "—" }
    var fpsText: String { fps > 0 ? String(format: "%.1f", fps) : "—" }
    var iouText: String { hasPrompt && iou > 0 ? String(format: "%.2f", iou) : "—" }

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
        return String(format: "enc %.1f/%.1f/%.1f  iou %.2f  %.1f Hz (%.2f×)  cont %.2f",
                      s.encoder.p50, s.encoder.p90, s.encoder.p99,
                      s.meanIoU, s.realizedHz, s.realizedStride, s.contentionRatio)
    }

    /// Reading plus what it cost to take. The cost belongs on screen because a detector
    /// that runs on the frame queue perturbs the latency it's meant to manage.
    var motionText: String {
        guard motionSource != .none else { return "off" }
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
            try await segmenter.load()   // pass encoderURL: to try a variant from Documents
            modelName = segmenter.encoderName
            self.segmenter = segmenter

            let worker = FrameWorker(segmenter: segmenter)
            worker.publish = { @Sendable [weak self] result in
                // Bind before the Task: a `weak self` capture is a var, and referencing a
                // captured var from concurrently-executing code is an error in Swift 6.
                guard let self else { return }
                Task { @MainActor in self.apply(result) }
            }
            worker.attach(to: camera)
            worker.configure(stride: strideSpec, cameraHz: cameraHz)
            self.worker = worker
        } catch {
            errorText = error.localizedDescription
        }
    }

    func toggle() async {
        if isRunning {
            camera.stop()
            isRunning = false
        } else {
            guard worker != nil else { errorText = errorText ?? "Models not loaded."; return }
            do {
                fps = 0
                lastFrameTime = 0
                try await camera.start()
                isRunning = true
            } catch {
                errorText = error.localizedDescription
            }
        }
    }

    func setPrompt(_ rect: CGRect?) {
        worker?.setPrompt(rect)
        hasPrompt = rect != nil
        if rect == nil { mask = nil; iou = 0 }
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
        if lastFrameTime > 0, result.timestamp > lastFrameTime {
            let instant = 1 / (result.timestamp - lastFrameTime)
            fps = fps == 0 ? instant : fps * 0.9 + instant * 0.1
        }
        lastFrameTime = result.timestamp

        frameSize = result.frameSize
        droppedFrames = result.dropped
        if let error = result.error { errorText = error }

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
