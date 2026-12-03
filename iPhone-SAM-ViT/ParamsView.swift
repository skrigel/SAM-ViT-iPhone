import SwiftUI

/// Every knob that defines a run, in one place. Changing any of these mid-recording
/// restarts the recording (see `RunModel.reconfigure`), so they're deliberately off the
/// camera screen — you set up a condition here, then go measure it.
struct ParamsView: View {
    @Bindable var model: RunModel

    /// `motionParams` rebuilds the detector on every write, so continuous controls edit a
    /// draft and commit once on release. Dragging a slider bound straight through would
    /// rebuild the detector ~60×/second and restart an in-flight recording each time.
    @State private var draft = MotionParams()

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle("Frame-bank memory", isOn: $model.useFrameBank)
                    Picker("Model", selection: $model.frameBankVariant) {
                        Text("Full (2 layers)").tag(FrameBankTracker.Variant.full)
                        Text("Sparse (1 layer, slim)").tag(FrameBankTracker.Variant.sparse)
                        Text("Pooled (1 layer, slim)").tag(FrameBankTracker.Variant.pooled)
                    }
                    Toggle("Encoder on Neural Engine", isOn: $model.frameBankEncoderOnNE)
                        .disabled(model.frameBankVariant == .full)
                    LabeledContent("Status", value: model.frameBankStatus)
                } header: {
                    Text("Tracker")
                } footer: {
                    Text("EfficientViT-SAM-L0 + adapters + EdgeTAM memory attention and SAM 2 decoder. Encodes every frame; the drawn box starts the track. Stride, motion and re-ID below are ignored while on. Sparse and pooled are the compressed models; only they can run the encoder on the Neural Engine.")
                }

                Section {
                    Picker("Stride", selection: $model.strideSpec) {
                        ForEach(StrideSpec.allCases, id: \.self) { spec in
                            Text(spec.label).tag(spec)
                        }
                    }
                    .pickerStyle(.segmented)

                    Picker("Camera", selection: $model.cameraHz) {
                        ForEach([15.0, 30.0, 60.0], id: \.self) { hz in
                            Text("\(Int(hz)) Hz").tag(hz)
                        }
                    }
                    .pickerStyle(.segmented)
                } header: {
                    Text("Encoder")
                } footer: {
                    Text("Stride is in camera frames; the encoder runs at camera ÷ stride. Group results by Hz when sweeping both.")
                }

                Section {
                    Picker("Signal", selection: $model.motionSource) {
                        ForEach(MotionSource.allCases, id: \.self) { source in
                            Text(source.label).tag(source)
                        }
                    }
                    .pickerStyle(.segmented)
                } header: {
                    Text("Motion signal")
                } footer: {
                    Text(signalFooter)
                }

                if model.motionSource != .none {
                    Section("Motion tuning") {
                        slider("Gain", value: $draft.gain, range: 0.1...5, format: "%.2f")
                        slider("Smoothing", value: $draft.smoothing, range: 0...0.95, format: "%.2f")

                        if model.motionSource == .device || model.motionSource == .fused {
                            slider("Horizontal FOV", value: $draft.horizontalFOV,
                                   range: 0.5...1.6, format: "%.2f rad")
                        }

                        if model.motionSource == .vision {
                            Stepper(value: $draft.visionStride, in: 1...8) {
                                LabeledContent("Vision stride", value: "every \(draft.visionStride)")
                            }
                            .onChange(of: draft.visionStride) { commit() }
                        }
                    }
                }

                Section {
                    TextField("e.g. handheld-pan-mug", text: $model.scene)
                        .autocorrectionDisabled()
                        .font(.system(.body, design: .monospaced))
                } header: {
                    Text("Scene label")
                } footer: {
                    Text("Written to the run's CSV header. The one variable the app can't measure.")
                }

                if model.isRecording {
                    Section {
                        Label("Recording — changing a parameter starts a new run",
                              systemImage: "exclamationmark.triangle")
                            .foregroundStyle(.orange)
                    }
                }
            }
            .navigationTitle("Params")
        }
        .onAppear { draft = model.motionParams }
    }

    private func slider(_ label: String, value: Binding<Double>,
                        range: ClosedRange<Double>, format: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            LabeledContent(label) {
                Text(String(format: format, value.wrappedValue))
                    .font(.system(.body, design: .monospaced))
            }
            Slider(value: value, in: range) { editing in
                if !editing { commit() }
            }
        }
    }

    private func commit() {
        guard draft != model.motionParams else { return }
        model.motionParams = draft
    }

    private var signalFooter: String {
        switch model.motionSource {
        case .box:    "Box-center displacement. Free — the tracker already computes the box."
        case .device: "Gyro + accelerometer. Predictive, and catches whole-scene pans the box can't see."
        case .vision: "Frame-to-frame registration. Measures scene motion directly, but costs real time on the frame queue."
        case .fused:  "Max of box and device. Fires when either says the scene is moving."
        case .none:   "Control condition — always zero. Isolates the stride mechanism from the signal."
        }
    }
}

#Preview {
    ParamsView(model: RunModel())
}
