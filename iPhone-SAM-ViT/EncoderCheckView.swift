import SwiftUI
import UIKit

/// Params → "Encoder accuracy check": a button that runs `EncoderCheck` and shows one row per encoder / chip.
@MainActor
@Observable
final class EncoderCheckModel {
    private(set) var isRunning = false
    private(set) var status = "Not run yet"
    private(set) var report: EncoderCheck.Report?
    private(set) var errorText: String?

    func run() {
        guard !isRunning else { return }
        isRunning = true
        errorText = nil
        Task.detached(priority: .userInitiated) {
            do {
                let report = try await EncoderCheck.run { message in
                    Task { @MainActor in self.status = message }
                }
                await MainActor.run {
                    self.report = report
                    self.status = "Done. Saved to Documents/\(report.csvURL.lastPathComponent)"
                    self.isRunning = false
                }
            } catch {
                await MainActor.run {
                    self.errorText = error.localizedDescription
                    self.status = "Failed"
                    self.isRunning = false
                }
            }
        }
    }
}

struct EncoderCheckSection: View {
    @State private var check = EncoderCheckModel()
    /// The check shares the GPU and Neural Engine with the live pipeline, so it is blocked while the camera runs.
    let cameraRunning: Bool

    var body: some View {
        Section {
            Button {
                check.run()
            } label: {
                HStack {
                    Text(check.isRunning ? "Running…" : "Run encoder check")
                    if check.isRunning { Spacer(); ProgressView() }
                }
            }
            .disabled(check.isRunning || cameraRunning)

            Text(check.status)
                .font(.footnote)
                .foregroundStyle(.secondary)
            if let error = check.errorText {
                Text(error).font(.footnote).foregroundStyle(.red)
            }

            if let report = check.report {
                Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 6) {
                    GridRow {
                        Text("Encoder, chip").gridColumnAlignment(.leading)
                        Text("mIoU")
                        Text("vs FP32")
                        Text("p50 ms")
                    }
                    .font(.caption.bold())
                    GridRow {
                        Text(report.referenceLabel).gridColumnAlignment(.leading)
                        Text(String(format: "%.1f", report.referenceMIoU))
                        Text("100")
                        Text("")
                    }
                    ForEach(report.results) { r in
                        GridRow {
                            Text(r.label).gridColumnAlignment(.leading)
                            if let error = r.error {
                                Text(error).foregroundStyle(.red).gridCellColumns(3)
                            } else {
                                Text(String(format: "%.1f", r.miouGT))
                                Text(String(format: "%.1f", r.agreementFP32))
                                    .foregroundStyle(r.agreementFP32 < 95 ? .red : .primary)
                                Text(String(format: "%.1f", r.encoderP50))
                            }
                        }
                    }
                }
                .font(.system(.caption, design: .monospaced))
            }
        } header: {
            Text("Encoder accuracy check")
        } footer: {
            Text(cameraRunning
                 ? "Stop the camera first: the check needs the GPU and Neural Engine to itself."
                 : "Runs each encoder and chip on 30 fixed DAVIS images (61 objects, box prompts) and compares the masks with the hand-drawn outlines (mIoU) and with PyTorch FP32 (vs FP32, 100 = identical). Takes a few minutes. Results are appended to Documents/encoder_check.csv.")
        }
    }
}

// MARK: - Energy benchmark

/// Params → "Energy benchmark": runs `EnergyBenchmark` while a Power Profiler trace records.
@MainActor
@Observable
final class EnergyBenchmarkModel {
    var settings = EnergyBenchmark.Settings()
    private(set) var isRunning = false
    private(set) var status = "Not run yet"
    private(set) var finishesAt: Date?
    private var task: Task<Void, Never>?

    func start() {
        guard !isRunning else { return }
        isRunning = true
        finishesAt = Date().addingTimeInterval(settings.totalSeconds + 20)   // + model loading
        UIApplication.shared.isIdleTimerDisabled = true                       // screen stays on, at a fixed level
        let settings = settings
        task = Task.detached(priority: .userInitiated) {
            let message: String
            do {
                let url = try await EnergyBenchmark.run(settings: settings) { text in
                    Task { @MainActor in self.status = text }
                }
                message = "Done. Saved Documents/\(url.lastPathComponent). Stop the trace now."
            } catch {
                message = "Failed: \(error.localizedDescription)"
            }
            await MainActor.run {
                self.status = message
                self.isRunning = false
                self.finishesAt = nil
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
    }

    func stop() { task?.cancel() }
}

struct EnergyBenchmarkSection: View {
    @State private var bench = EnergyBenchmarkModel()
    let cameraRunning: Bool

    var body: some View {
        Section {
            Toggle("Reverse round too", isOn: $bench.settings.reverseRound)
                .disabled(bench.isRunning)
            if bench.isRunning {
                Button("Stop", role: .destructive) { bench.stop() }
            } else {
                Button("Run energy benchmark") { bench.start() }
                    .disabled(cameraRunning)
            }
            // Static text only, no spinner: an animation would add GPU work to the idle baseline.
            Text(bench.status).font(.footnote).foregroundStyle(.secondary)
            if let end = bench.finishesAt {
                Text("Finishes about \(end.formatted(date: .omitted, time: .shortened)). Don't touch the phone.")
                    .font(.footnote)
            }
        } header: {
            Text("Energy benchmark")
        } footer: {
            Text("""
                For plot 2 (energy per encoder pass). Alternates idle \(Int(bench.settings.idleSeconds)) s and each \
                encoder flat out for \(Int(bench.settings.runSeconds)) s: stock GPU, stock Neural Engine, ANE-safe \
                Neural Engine, ANE-safe GPU. About \(Int((bench.settings.totalSeconds / 60).rounded(.up))) min. \
                Start a Power Profiler trace first, on battery (not charging), brightness fixed, phone cool. \
                Segments are marked in Points of Interest and saved to Documents/energy_benchmark-….csv.
                """)
        }
    }
}
