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
                    LabeledContent("Status", value: model.frameBankStatus)
                } header: {
                    Text("Tracker")
                } footer: {
                    Text("EfficientViT-SAM-L0 + adapters + EdgeTAM memory attention and SAM 2 decoder. Encodes every frame; the drawn box starts the track. Stride, motion and re-ID below are ignored while on.")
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
                    Toggle("Box displacement", isOn: $model.motionSignals.box)
                    Toggle("Camera rotation (gyro)", isOn: $model.motionSignals.imu)
                    Toggle("Scene translation (Vision)", isOn: $model.motionSignals.vision)
                    LabeledContent("Signal", value: model.motionSignals.label)
                        .font(.system(.body, design: .monospaced))
                } header: {
                    Text("Motion signals")
                } footer: {
                    Text(signalFooter)
                }

                if !model.motionSignals.isOff {
                    Section("Motion tuning") {
                        slider("Gain", value: $draft.gain, range: 0.1...5, format: "%.2f")
                        slider("Smoothing", value: $draft.smoothing, range: 0...0.95, format: "%.2f")

                        if model.motionSignals.imu {
                            slider("Horizontal FOV", value: $draft.horizontalFOV,
                                   range: 0.5...1.6, format: "%.2f rad")
                        }

                        if model.motionSignals.vision {
                            Stepper(value: $draft.visionStride, in: 1...8) {
                                LabeledContent("Vision stride", value: "every \(draft.visionStride)")
                            }
                            .onChange(of: draft.visionStride) { commit() }
                        }
                    }
                }

                Section {
                    LabeledContent("Policy", value: model.controller.policyLabel)
                        .font(.system(.body, design: .monospaced))
                } header: {
                    Text("Adaptation policy")
                } footer: {
                    Text("""
                    The loop and the three device-feedback legs live on the Feedback tab, \
                    where each sits next to what it is currently doing.
                    """)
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

                EncoderCheckSection(cameraRunning: model.isRunning)
                EnergyBenchmarkSection(cameraRunning: model.isRunning)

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
        .onAppear {
            draft = model.motionParams
        }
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
        guard !model.motionSignals.isOff else {
            return "Control condition — always zero. Isolates the stride mechanism from the signal."
        }
        return """
        Combined by max, so adding a signal can only raise the reading. Box is free and \
        reactive (known after the decoder). Gyro is free and predictive — it can pull an \
        encode onto the current frame — and catches whole-scene pans the box can't see. \
        Vision is the only one that measures camera translation, and the only one that costs \
        real time on the frame queue; that cost shows up in motion_ms.
        """
    }
}

#Preview {
    ParamsView(model: RunModel())
}
