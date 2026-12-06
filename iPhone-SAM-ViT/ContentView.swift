import SwiftUI

struct ContentView: View {
    // The model is owned here rather than in RunView because the camera, the live
    // metrics and the parameter knobs are now three tabs reading one run.
    @State private var model = RunModel()

    var body: some View {
        TabView {
            Tab("Run", systemImage: "camera") {
                RunView(model: model)
            }
            Tab("Metrics", systemImage: "chart.line.uptrend.xyaxis") {
                MetricsView(model: model)
            }
            Tab("Params", systemImage: "slider.horizontal.3") {
                ParamsView(model: model)
            }
            Tab("Feedback", systemImage: "arrow.trianglehead.2.clockwise") {
                DeviceStateView(model: model)
            }
            Tab("Plan", systemImage: "cpu") {
                ComputePlanView()
            }
        }
        // Load models once for the whole app, not per-tab-appearance.
        .task { await model.prepare() }
    }
}

#Preview {
    ContentView()
}
