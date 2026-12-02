import Foundation
import os

/// Signpost instrumentation, so an Instruments trace can be cut up by run and by stage
/// without a stopwatch.
///
/// The problem this solves: Power Profiler reports power over *wall-clock time*, while
/// `runs.csv` reports latency and quality over *runs*. Joining them by hand means reading
/// a start time off one and scrubbing the other. Signposts put the run boundaries into the
/// trace itself, so a run becomes a range selection and every power lane is then scoped to
/// exactly that config.
///
/// Two categories on purpose:
///   - `runs` uses `.pointsOfInterest`, the one track Instruments lets you range-select
///     against. Run boundaries and thermal transitions go here, and nothing else — the
///     track is only useful while it stays sparse.
///   - `frames` is per-frame and far too dense for Points of Interest. It feeds the
///     `os_signpost` instrument, where encode/decode intervals line up against the
///     CPU/GPU power lanes.
///
/// Cost when not recording: `OSSignposter` checks `isEnabled` internally and the calls
/// compile down to near-nothing, so these stay in release builds. The one thing to avoid
/// is building an interpolated message at frame rate — hence no metadata on `frames`.
enum Signposts {

    static let subsystem = "iPhone-SAM-ViT"

    /// Run boundaries and thermal transitions. Sparse by design.
    static let runs = OSSignposter(subsystem: subsystem, category: .pointsOfInterest)

    /// Per-frame stage intervals. Dense; read with the `os_signpost` instrument.
    static let frames = OSSignposter(subsystem: subsystem, category: "frames")

    // Names are `StaticString` because the signpost API requires it.
    static let runName: StaticString = "run"
    static let encodeName: StaticString = "encode"
    static let decodeName: StaticString = "decode"
    static let motionName: StaticString = "motion"
    /// Frame-bank mode only (FrameBankTracker): the two stages the memory adds.
    static let memoryAttentionName: StaticString = "memory_attention"
    static let memoryEncodeName: StaticString = "memory_encode"

    /// Marks a thermal transition in Points of Interest.
    ///
    /// Worth its own event rather than relying on Power Profiler's own thermal lane: this
    /// one is stamped from the same process and clock as the run interval, so "the encoder
    /// slowed down here" and "the device went to `serious` here" are directly comparable
    /// rather than approximately aligned.
    static func thermalChanged(to label: String) {
        runs.emitEvent("thermal", "\(label, privacy: .public)")
    }
}
