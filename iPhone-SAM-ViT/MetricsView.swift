import SwiftUI

/// The full live readout, at a size you can actually read. Everything here is observation
/// only — no knobs — so switching to this tab mid-run can't perturb the run.
struct MetricsView: View {
    let model: RunModel

    var body: some View {
        NavigationStack {
            List {
                Section("Latency") {
                    row("Encode", model.encodeText)
                    row("Decode", model.decodeText)
                }

                Section("Throughput") {
                    row("FPS", model.fpsText)
                    row("Dropped frames", "\(model.droppedFrames)")
                    row("Encode rate", model.encodeRateText)
                    row("Realized stride", model.realizedStrideText)
                }

                Section("Quality") {
                    row("IoU (pred)", model.iouText)
                    row("Motion", model.motionText)
                }

                Section("Device") {
                    row("Model", model.modelName)
                    row("Thermal", model.thermalText)
                }

                Section("Configuration") {
                    row("Stride", model.strideSpec.label)
                    row("Signal", model.motionSignals.label)
                    row("Camera", String(format: "%.0f Hz", model.cameraHz))
                    if !model.scene.isEmpty { row("Scene", model.scene) }
                }

                if let summary = model.summaryText {
                    Section("Last run") {
                        Text(summary)
                            .font(.system(.footnote, design: .monospaced))
                            .foregroundStyle(.green)
                    }
                }

                if let error = model.errorText {
                    Section("Error") {
                        Text(error).foregroundStyle(.red)
                    }
                }
            }
            .navigationTitle("Metrics")
            .overlay {
                if !model.isRunning && model.encodeMS == 0 {
                    ContentUnavailableView("Not running",
                                           systemImage: "gauge.with.dots.needle.bottom.0percent",
                                           description: Text("Start a run from the Run tab."))
                }
            }
        }
    }

    private func row(_ label: String, _ value: String) -> some View {
        LabeledContent(label) {
            Text(value).font(.system(.body, design: .monospaced))
        }
    }
}

#Preview {
    MetricsView(model: RunModel())
}
