import SwiftUI

/// The control plane, on its own tab: the loop that decides how much work is *needed*, and the
/// three device legs that decide how much is *affordable*.
///
/// Separate from Params because these knobs are only legible next to what they're currently
/// doing — "thermal ceiling: on" means nothing without "and right now it is holding you to
/// 50%". Each leg is a toggle paired with its live reading, so a run can be read as
/// "which leg is binding?" rather than inferred afterwards from the CSV.
///
/// Every control here restarts an in-flight recording (see `RunModel.reconfigure`), same as
/// Params, because a policy change mid-run would silently mix two configs into one file.
struct DeviceStateView: View {
    @Bindable var model: RunModel

    /// Sliders rebuild the controller on every write, so they edit a draft and commit on release.
    @State private var policy = StrideController()

    var body: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent("Policy", value: model.controller.policyLabel)
                        .font(.system(.body, design: .monospaced))
                    LabeledContent("Binding leg", value: model.bindingLegText)
                        .font(.system(.body, design: .monospaced))
                        .foregroundStyle(model.bindingLegText == "none" ? Color.secondary : .orange)
                } header: {
                    Text("Now")
                } footer: {
                    Text("""
                    The binding leg is whichever ceiling is currently lowest. "none" means the \
                    stride spec itself is the only limit — the device is not constraining \
                    anything, and any difference from the published policy is coming from the \
                    loop, not from device state.
                    """)
                }

                loopSection
                thermalSection
                budgetSection
                dropsSection

                Section {
                    Text("""
                    All three legs are inert at a fixed stride: `.every(n)` collapses the \
                    bounds to a point on purpose, so those runs stay pinned as controls. \
                    Switch to adaptive on the Params tab to exercise them.
                    """)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Feedback")
            .onAppear { policy = model.controller }
        }
    }


    // MARK: Loop

    private var loopSection: some View {
        Section {
            Picker("Loop", selection: $policy.loop) {
                ForEach(StrideController.Loop.allCases, id: \.self) { loop in
                    Text(loop.label).tag(loop)
                }
            }
            .pickerStyle(.segmented)
            .onChange(of: policy.loop) { commit() }

            if policy.loop == .sliding {
                slider("α (motion vs IoU)", $policy.motionWeight, 0...1, "%.2f")
                reading("Demand", String(format: "%.3f", model.demand))
            }
        } header: {
            Text("Loop — how much work is needed")
        } footer: {
            Text(loopFooter)
        }
    }

    // MARK: Device legs

    private var thermalSection: some View {
        Section {
            Toggle("Thermal ceiling", isOn: $policy.thermalEnabled)
                .onChange(of: policy.thermalEnabled) { commit() }

            if policy.thermalEnabled {
                reading("Observed", model.thermalText)
                reading("Applied", model.thermalApplied)
                reading("Ceiling", String(format: "%.0f%%", model.thermalCeiling * 100))
                slider("Release hold", $policy.thermalReleaseSeconds, 0...30, "%.0f s")
            }
        } header: {
            Text("Thermal · low power")
        } footer: {
            Text("""
            Drops the instant the state worsens, lifts only after the cooler state has held \
            for the release window — without that asymmetry the rate oscillates across the \
            boundary. "Applied" lagging "observed" is the ratchet working, not a bug. \
            .fair is treated as .nominal: in practice they are not distinguishable.
            """)
        }
    }

    private var budgetSection: some View {
        Section {
            Toggle("Latency budget", isOn: $policy.budgetEnabled)
                .onChange(of: policy.budgetEnabled) { commit() }

            if policy.budgetEnabled {
                reading("Ceiling", model.budgetCeilingText)
                reading("Compute / s", model.computePerSecondText)
                slider("Headroom", $policy.budgetHeadroomMS, 0...400, "%.0f ms")
            }
        } header: {
            Text("Encode latency vs frame budget")
        } footer: {
            Text("""
            The decoder runs on every camera frame whatever the stride does, so the encoder \
            only gets what is left of one second of wall clock. "Compute / s" is the same \
            quantity the poster plots — at 1000 ms the pipeline is exactly at the wall and \
            the camera starts dropping. Headroom is what stays unclaimed for everything else.
            """)
        }
    }

    private var dropsSection: some View {
        Section {
            Toggle("Dropped frames", isOn: $policy.dropsEnabled)
                .onChange(of: policy.dropsEnabled) { commit() }

            if policy.dropsEnabled {
                reading("Drop rate", String(format: "%.3f /frame", model.dropRate))
                reading("Ceiling", String(format: "%.0f%%", model.dropCeiling * 100))
                reading("Total dropped", "\(model.droppedFrames)")
                slider("Sensitivity", $policy.dropSensitivity, 0...4, "%.2f")
            }
        } header: {
            Text("Dropped frames")
        } footer: {
            Text("""
            The most direct evidence the pipeline is over-subscribed — it needs no model of \
            what anything costs. Caveat: at stride 1 the decoder alone can exceed the frame \
            period, so drops are expected and constant there and this leg becomes close to a \
            fixed throttle rather than a response. Check the drop rate before reading a \
            result as adaptation.
            """)
        }
    }

    // MARK: Pieces

    private func reading(_ label: String, _ value: String) -> some View {
        LabeledContent(label) {
            Text(value).font(.system(.body, design: .monospaced))
        }
        .foregroundStyle(.secondary)
    }

    private func slider(_ label: String, _ value: Binding<Double>,
                        _ range: ClosedRange<Double>, _ format: String) -> some View {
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

    private var loopFooter: String {
        switch policy.loop {
        case .legacy:
            """
            The published rule: binary thresholds, motion > 0.03 or IoU < 0.6 speeds up, \
            otherwise decay. Stepped twice per frame. With every leg below off, this \
            reproduces the poster's adaptive point exactly.
            """
        case .sliding:
            """
            Continuous demand, one step per frame. α = 1.00 is pure feedforward (motion \
            decides alone); α = 0.00 is pure feedback, and the control for the fact that \
            predicted IoU is both an input here and a tempting thing to score runs on.
            """
        }
    }

    private func commit() {
        guard policy != model.controller else { return }
        model.controller = policy
    }

}

#Preview {
    DeviceStateView(model: RunModel())
}
