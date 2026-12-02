# Frame-bank iPhone handoff

This branch integrates Sophia's `video/framebank` pipeline into the Swift app and retains the original box-feedback tracker. It is based on `main` at `f15697c`, with upstream frame-bank sources/adapters from `video/framebank` (`546b7a4d4a100761ae5110ce890672d6a82cb9ad`). All phone measurements below are from an iPhone 15 Pro on iOS 27.2.1.

## Working configuration

Select Params → Tracker → Frame bank (GPU test). The image encoder and memory attention permit CPU/GPU execution; decoder and memory encoders stay CPU-only. The six exported packages remain FP32. Optimized exact bicubic preprocessing, direct normalization into the model input buffer, and the contiguous tensor-copy path are enabled. Memory history, bfloat16 cache rounding, prompt initialization, and reset semantics match the reference implementation. Motion/re-ID/box feedback are bypassed in frame-bank mode.

Latest live run: 120 frames, 2.89 updates/s, median preprocessing 21.13 ms and total processing 335.84 ms, no recorded errors, Low Power Mode off. The user reported that the mask still looked good. Live camera accuracy against ground truth and energy consumption have NOT been measured. This recording spans about 41 seconds between first and last results, not a 90-second sustained benchmark.

## Evidence available for the poster

| Controlled replay change | Original mean total | Candidate mean total | Mask comparison |
|---|---:|---:|---|
| Contiguous tensor copy | 297.84 ms | 296.79 ms | Exactly equal; no meaningful speedup established |
| Optimized resize | 305.05 ms | 290.66 ms | Exactly equal; final original pass warmed to fair |
| Direct input buffer | 292.19 ms | 288.47 ms | Exactly equal; nominal thermal state throughout |

Each replay uses the same 18 saved frames, one warm-up, and A–B–B–A order (36 measured frames per method). Timing excludes camera/UI rendering. These are small, single-clip experiments, not a DAVIS quality benchmark. Do not convert them into a live FPS or energy-saving claim. Some total-time differences come from unchanged stages and normal timing variation.

Selected live observations: CPU-only Release 1.70 FPS; initial encoder/attention GPU mode 2.61 FPS; resize plus direct input 2.89 FPS. These are separate live runs with different scenes, durations and thermal histories, so they are not controlled speedup measurements. A later pre-resize run also reached 2.74 FPS. Use raw measurements and report conditions, rather than cherry-picking a baseline.

Raw phone CSVs, replay JSON reports, and comparison summaries are in `video_framebank/results/iphone/`. `video_framebank/SWIFT.md` describes implementation and tests. Native Mac reference parity is separate from phone timing: the first GPU configuration had minimum mask IoU 0.999940825 against Python on 18 frames. These local checks do not establish the full Core ML pipeline's DAVIS score; upstream README accuracy numbers belong to its stated evaluation protocol.

## Integration with the team's other branches

At handoff, remote branches `video/framebank-app` and `video/framebank-app-fixes` also contain an iPhone integration, based on `profiling`. They use a different five-package FP16 export and different Swift/runtime APIs. This branch uses six FP32 packages and variable memory length without dummy padding. The model loaders and packages are not interchangeable.

Agree on the final integration branch before merging. Likely conflict points are FrameBankTracker, FrameWorker, RunView, ParamsView, MetricsView, ContentView, Telemetry, and Models/FrameBank. Nothing here merges, replaces, or pushes to the team's app/profiling branches.

Model/export size, app bundle size, and runtime memory are different quantities. The current FP32 export/packaging affects model storage; memory-bank state affects runtime memory. The observed process memory is not a direct measurement of the bank alone. No power/energy measurements are included.

## Models and building

Generated models and replay binaries are intentionally excluded from Git. One FP32 encoder weight file exceeds GitHub's normal 100 MB file limit. A separately prepared archive, `framebank-ios-models-fp32.zip`, contains only the validated model export, its checksum manifest, and replay fixtures; it is not a source snapshot. Download it from the [model archive prerelease](https://github.com/skrigel/SAM-ViT-iPhone/releases/tag/framebank-ios-2026-12-02), extract it at the repository root, then run:

```sh
python3 video_framebank/bundle_swift_models.py --replay
```

The bundler verifies model and replay checksums before copying into the app. Archive size/hash are in `video_framebank/MODEL_ARCHIVE.json`. Do not substitute the older source-containing export archive for the current branch checkout. To regenerate models instead, follow `video_framebank/COREML.md`; the exporter now writes the bundler manifest after all component fixture checks pass. Run full sequence validation separately.

Open `iPhone-SAM-ViT.xcodeproj`, select your signing team, and build Release for the phone. This branch leaves the shared project signing settings unchanged; local installs used command-line overrides. To run without replay fixtures, the live tracker still works, but starting Replay reports the missing fixture.

## Remaining work and disabled experiments

- Agree on which app branch to integrate; do not combine incompatible model files and loaders.
- Run the profiling scenarios needed by the poster, including consistent scene/device/thermal settings and the requested run duration. Stride sweeps belong to the baseline tracker; frame-bank mode processes every accepted frame.
- Validate live Clear/reselection/Stop/Start/background behavior, longer thermal/memory stability, and broader tracking quality.
- The attention-input reuse candidate is disabled in live tracking. Its local 216-frame ABBA replay matches masks exactly, but no phone speed measurement exists. Replay → Attention input reuse explicitly selects it; each pass repeats the 18-frame clip three times to exercise a full bank.
- GPU memory encoding alone was not promoted: the local test changed a handful of boundary pixels, so it did not meet the exact-mask criterion. Details are in `MEMORY_GPU_EXPERIMENT.json`.

Nothing is submitted to the course or sent to the team automatically. The poster and final shared branch need team coordination.
