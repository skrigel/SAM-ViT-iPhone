import SwiftUI

#if canImport(UIKit)
import UIKit
#endif

/// Lists the CSVs in Documents/telemetry and hands them to the share sheet.
///
/// `runs.csv` is pinned to the top because it's the file you actually plot: one row per
/// run, appended across launches. The per-frame files are for drilling into a single run.
struct TelemetryExportView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var files: [URL] = []
    @State private var sharing: URL?

    var body: some View {
        NavigationStack {
            List {
                if files.isEmpty {
                    ContentUnavailableView("No recordings yet",
                                           systemImage: "doc.text",
                                           description: Text("Press Record while tracking."))
                }
                ForEach(files, id: \.self) { url in
                    Button {
                        sharing = url
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(url.lastPathComponent)
                                    .font(.system(.footnote, design: .monospaced))
                                Text(Self.size(of: url))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Image(systemName: "square.and.arrow.up").foregroundStyle(.secondary)
                        }
                    }
                }
            }
            .navigationTitle("Telemetry")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear(perform: reload)
            #if canImport(UIKit)
            .sheet(item: $sharing) { url in ShareSheet(items: [url]) }
            #endif
        }
    }

    private func reload() {
        let contents = (try? FileManager.default.contentsOfDirectory(
            at: TelemetryLog.directory, includingPropertiesForKeys: nil)) ?? []
        files = contents
            .filter { $0.pathExtension == "csv" }
            .sorted { a, b in
                if a.lastPathComponent == "runs.csv" { return true }
                if b.lastPathComponent == "runs.csv" { return false }
                return a.lastPathComponent > b.lastPathComponent
            }
    }

    private static func size(of url: URL) -> String {
        let bytes = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        return ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }
}

extension URL: @retroactive Identifiable {
    public var id: String { absoluteString }
}

#if canImport(UIKit)
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
#endif
