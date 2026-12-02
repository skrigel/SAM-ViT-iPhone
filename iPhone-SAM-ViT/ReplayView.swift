import SwiftUI
import Foundation
import QuartzCore

struct ReplayView: View {
    let model: RunModel
    @Environment(\.scenePhase) private var scenePhase
    @State private var experiment: ReplayExperiment = .inputBuffer
    @State private var running = false
    @State private var status = "Let the phone cool to nominal and turn off Low Power Mode. This test uses a saved clip; the camera stays off."
    @State private var control: ReplayControl?
    @State private var resultURL: URL?

    var body: some View {
        NavigationStack {
            Form {
                Section("Controlled comparison") {
                    Picker("Test", selection: $experiment) {
                        ForEach(ReplayExperiment.allCases, id: \.self) { test in
                            Text(test.label).tag(test)
                        }
                    }
                    .disabled(running)
                    Text("Original (A) versus optimized (B). One warm-up, then A–B–B–A order. Attention input reuse repeats the 18-frame clip three times per pass to test a full memory bank. Only the selected operation changes.")
                    Text(status)
                    if running {
                        ProgressView()
                        Button("Cancel") { control?.cancel() }
                    } else {
                        Button("Start replay comparison") { start() }
                    }
                    if let resultURL {
                        ShareLink("Export replay results", item: resultURL)
                    }
                }
            }
            .navigationTitle("Replay")
        }
        .onAppear { model.suspend() }
        .onDisappear { control?.cancel() }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { control?.cancel() }
        }
    }

    private func start() {
        guard !running else { return }
        guard !ProcessInfo.processInfo.isLowPowerModeEnabled else {
            status = "Turn off Low Power Mode before starting."; return
        }
        guard ProcessInfo.processInfo.thermalState == .nominal else {
            status = "The phone is still warm. Let it cool, then try again."; return
        }
        model.suspend()
        let selectedExperiment = experiment
        let token = ReplayControl()
        control = token
        running = true
        resultURL = nil
        status = "Loading the saved clip and warming up the models…"
        Task {
            do {
                let url = try await Task.detached(priority: .userInitiated) {
                    try ReplayBenchmark.run(control: token, experiment: selectedExperiment) { message in
                        Task { @MainActor in status = message }
                    }
                }.value
                resultURL = url
                status = "Finished. Results saved; ready for comparison."
            } catch is CancellationError {
                status = "Cancelled. No completed comparison was saved."
            } catch {
                status = error.localizedDescription
            }
            running = false
            control = nil
        }
    }
}

