import Foundation
import QuartzCore

#if os(iOS)
import UIKit
#endif

/// Device state an app can actually read on iOS, at a precision worth recording.
///
/// Deliberately excluded:
///   - **Battery level.** `UIDevice.batteryLevel` is quantized to 5% steps, so a run of a
///     minute or two reads a delta of exactly zero. Recording it implies a precision that
///     doesn't exist. Energy belongs in Instruments — see EXPERIMENTS.md.
///   - **Per-rail power.** No iOS API. The PDF's mJ/inference figures came from `macmon`
///     on a Mac.
///   - **Other apps' CPU/GPU/ANE use.** Not observable. Contention has to be inferred from
///     your own latency rising above its own baseline — see `RunSummary.contentionRatio`.
struct DeviceSample: Sendable {
    var timestamp: CFTimeInterval = 0
    var thermal: ProcessInfo.ThermalState = .nominal
    var lowPowerMode = false
    /// Headroom before the OS starts killing the app, in MB.
    var availableMemoryMB: Double = 0
    /// This process's CPU utilization since the previous sample, in percent of one core.
    var cpuPercent: Double = 0

    var thermalLabel: String {
        switch thermal {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}

/// Samples device state once a second, as in the PDF's architecture diagram.
///
/// 1 Hz is deliberate: thermal state changes on the order of minutes, and polling faster
/// would add measurable CPU to the thing being measured.
final class DeviceMonitor: @unchecked Sendable {

    private let lock = NSLock()
    private var sample = DeviceSample()
    private var timer: DispatchSourceTimer?
    private let queue = DispatchQueue(label: "device.monitor", qos: .utility)

    // CPU accounting needs deltas, not absolutes.
    private var lastCPUSeconds: Double = 0
    private var lastCPUWall: CFTimeInterval = 0

    /// Latest sample. Safe to read from any queue; the frame queue reads it per frame.
    var current: DeviceSample { lock.withLock { sample } }

    func start() {
        refresh()

        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 1, repeating: 1)
        timer.setEventHandler { [weak self] in self?.refresh() }
        timer.resume()
        self.timer = timer
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }

    private func refresh() {
        var next = DeviceSample()
        next.timestamp = CACurrentMediaTime()

        let info = ProcessInfo.processInfo
        next.thermal = info.thermalState
        next.lowPowerMode = info.isLowPowerModeEnabled

        #if os(iOS)
        next.availableMemoryMB = Double(os_proc_available_memory()) / 1_048_576
        #endif

        let cpuSeconds = Self.processCPUSeconds()
        let now = next.timestamp
        lock.withLock {
            if lastCPUWall > 0, now > lastCPUWall {
                next.cpuPercent = (cpuSeconds - lastCPUSeconds) / (now - lastCPUWall) * 100
            }
            lastCPUSeconds = cpuSeconds
            lastCPUWall = now
            sample = next
        }
    }

    /// Total CPU seconds this process has consumed across all live threads.
    private static func processCPUSeconds() -> Double {
        var info = task_thread_times_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_thread_times_info>.size / MemoryLayout<natural_t>.size
        )
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_THREAD_TIMES_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return 0 }

        let user = Double(info.user_time.seconds) + Double(info.user_time.microseconds) / 1e6
        let system = Double(info.system_time.seconds) + Double(info.system_time.microseconds) / 1e6
        return user + system
    }
}
