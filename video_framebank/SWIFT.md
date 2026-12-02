# Swift frame-bank integration

The app now offers **Params → Tracker → Frame bank (verification)** alongside the original box-feedback tracker. Select a fresh box after switching modes. This is a float32, CPU-only correctness build, not an optimized iPhone performance result.

**Frame bank (GPU test)** enables `cpuAndGPU` for the image encoder and memory attention, keeping decoders and memory encoders on CPU. Core ML chooses operation placement within the allowed devices. This restores the fastest measured configuration: 2.61 updates/s and median total processing 354 ms on iPhone. The all-stage GPU experiment was slower at 2.41 updates/s and 388 ms; these were separate live runs with different thermal histories, so they are not a controlled benchmark.

The current candidate changes only contiguous tensor copying relative to the first GPU tracker. Contiguous outputs use a direct copy; padded/transposed outputs retain stride-aware flattening, with finite-value rejection on both paths. The 18 reference masks are exactly identical to the first GPU candidate (minimum IoU against Python 0.999940825). Reset replay is exact and prediction errors clear the bank. See `COPY_RESULTS.json` and `tests/TensorCheck.swift`. Phone tests of the copy-only candidate produced 2.80 and 2.86 updates/s over short 8.6 s and 13.0 s result spans, but 2.20 updates/s over the longest 51.9 s span (all thermal fair), versus 2.61 for the earlier candidate. No sustained speed improvement is established; see `out/iphone-validation/copy-first-runs/comparison.json`. Its telemetry again has `encoder_units=cpuAndGPU`, `decoder_units=cpuOnly`; distinguish it from the first GPU run by the recording ID and this source-hash record.

The CPU verification mode remains available. Historical parity reports are in `GPU_RESULTS.json` and `GPU_ALL_RESULTS.json`, and phone recordings under `out/iphone-validation/`. Model packages, preprocessing, and memory history are unchanged. Reproduce the current GPU parity check using `NativeCheck` with `--gpu` appended to its fixture, package, and output-directory arguments. One reference clip is not a broad tracking-quality guarantee.

## Build and run

1. Export the six packages as described in `COREML.md`, or unpack the validated export archive into this checkout.
2. Run `python video_framebank/bundle_swift_models.py`. It verifies the export checksums and copies six packages plus three constants to `iPhone-SAM-ViT/Models/FrameBank/`.
3. Open `iPhone-SAM-ViT.xcodeproj` in Xcode. The existing synchronized app folder includes the new Swift sources and generated model resources. Build with the project's supported iOS SDK and signing team.
4. Start capture, select **Frame bank (verification)** in Params, then draw a box in Run. The first frame initializes prompt memory; subsequent processed frames propagate using the bank. Baseline stride/motion settings are disabled for this mode.

Generated packages are ignored by Git (about 211 MiB uncompressed); the bundling step is required in a fresh checkout. The shared export archive carries them. No tracked baseline model has been replaced.

## State and reset behavior

- Keep prompt spatial memory plus six recent non-prompt spatial memories, and independently keep the prompt pointer plus fifteen recent pointers.
- Match the Python predictor's bfloat16 cache rounding, temporal positions, pointer order, and rotary coefficients. The memory encoder receives unconditioned current-frame features.
- Selection, including selecting exactly the same rectangle, creates a new session. Clear, Stop/Start, mode changes and app backgrounding invalidate in-flight results and release the bank on the frame queue.
- The UI checks the session again when a result arrives on the main actor. A result queued before Clear cannot repaint the mask afterward.
- Geometry changes and prediction errors discard the bank and require a fresh selection. Memory entries commit only after every output has passed validation.
- Dropped capture frames never enter the bank. The processed-frame index advances once per successful prediction.
- Motion prediction, re-identification and box-feedback updates are bypassed in frame-bank mode.

Preprocessing matches the captured **Pillow 13.0.0** RGB bicubic path, including pass order and intermediate byte rounding. Frames stretch to 1024 square; box axes scale independently. Display masks resize the decoder's 256-square logits directly to the frame, then threshold. The 1024-square logits are used for memory encoding only.

## Validation

Run `.venv-framebank/bin/python video_framebank/run_swift_checks.py` after preparing the reference fixtures and exports. It builds native Swift executables with Apple's command-line tools, then runs:

- Bank packing/eviction and pointer ordering over 40 entries; bfloat16 tie rounding; invalid-entry rejection; reset.
- Exact preprocessing comparisons on the reference image and five synthetic geometries, including portrait 720×1280, one-pixel images, and BGRA row padding/channel order.
- Production-worker race checks using controlled capture/inference doubles: Clear, identical-box reselection, mode change during inference, and invalidation of a result already queued to the UI.
- The actual six Core ML models with the actual Swift host on 18 reference frames, including spatial eviction and pointer saturation. Per-frame mask IoU must be at least 0.99. Reset and first-frame replay must match exactly. A malformed-input prediction must clear the bank.

Results and logs go to `out/swift-validation/`; `SWIFT_RESULTS.json` records this run. This is one clip, not a DAVIS benchmark. Native Mac checks do not prove iPhone camera behavior or speed.

## Profiling and telemetry

Signposts in category `framebank`: `encoder`, `decoder`, `memory_attention`, `memory_encoder`. Per-frame CSV adds `presence_logit`, `memory_attention_ms`, `memory_encoder_ms`, and `bank_frames`. Presence logits are not IoU; the IoU columns are blank for this mode. Model/compute-unit metadata identifies the verification package and CPU-only placement. Its cold-load/first-prediction summary fields remain unmeasured (zero), rather than copying baseline model timings. First use loads the models on the frame queue; subsequent frames reuse them.

## Remaining device checks

An unsigned Debug build for a physical iOS device passed with Xcode 27.2 and the iOS 27.2 SDK. The built app contains all six compiled frame-bank models and all three constants at the bundle root, which the runtime resource lookup supports. Swift compilation has no warnings. The state checks passed again after marking the pure cache-rounding helper nonisolated; telemetry configuration JSON is now encoded before dispatch to the writer queue. See `IOS_BUILD_RESULTS.json` for the checked source hashes and scope.

The signed app is installed on an iPhone 15 Pro running iOS 27.2.1. CPU-only Release tracking recorded 66 frames without errors at 1.70 updates/s, with median total processing time 593 ms (encoder 281 ms, memory attention 203 ms). Low Power Mode was disabled; thermal states included nominal and fair. Raw recordings are under `out/iphone-validation/`. The Debug comparison had only three frames and Low Power Mode enabled, so its roughly 15.6× slower update rate does not isolate compiler optimization. Visual alignment, reset behavior, sustained thermal testing, and the GPU candidate still need device validation.

On device, verify the bundled resources load, the portrait mask aligns with the selected object, and Clear/reselection/Stop/restart/mode switches/backgrounding work during a long prediction. Exercise camera interruption/geometry changes. Record memory, dropped frames and thermal behavior over a sustained run; compare matching scenes with the baseline. Do not label this CPU verification build a GPU/ANE benchmark or change placement without repeating parity checks.

## Controlled on-device copy replay

The Replay tab stops camera capture and compares the original stride-aware tensor flattening (A) with the contiguous-copy fast path (B). It uses the same loaded tracker, frozen reference RGB frames and prompt box, with GPU eligibility only for encoder and attention. Each pass resets the bank. One full warm-up pass precedes four timed passes in A–B–B–A order; each contains the same 18 frames. The tensor-copy selector is the only inference-path difference.

Start with Low Power Mode off and thermal state nominal. The runner records thermal state around each frame and stops if it reaches serious/critical or Low Power Mode is enabled. Leaving Replay or backgrounding cancels at the next frame boundary. The start gate does not guarantee that temperatures remain equal across passes; inspect the logged states before interpreting a small difference.

Timing includes preprocessing, inference, and binary-mask resizing; it excludes clip/model loading, output comparisons, progress updates, and live-camera rendering. Each mask is compared with the matching frame of the first A pass. Results are saved atomically to app Documents/replay/copy-replay-<UUID>.json only after completion. They can be shared from Replay or retrieved with devicectl's appDataContainer file service. Compare A/B within this report, not replay FPS directly against live-camera FPS.

To bundle the clip in a fresh checkout, copy the 18 `out/swift-fixtures/rgb_*.bin` files to `iPhone-SAM-ViT/ReplayFixtures/` before building. The generated directory is ignored by Git. `tests/ReplayCheck.swift` runs the same benchmark runner locally with explicit fixture/model/output directories and checks cancellation, ABBA ordering, 72 measurement rows, and exactly equal masks.

Controlled iPhone replay completed: original copy mean 297.843 ms versus fast copy 296.792 ms (1.051 ms / 0.35% reduction), 36 frames per method in ABBA order. Every compared mask was exactly equal; thermal state stayed nominal and Low Power Mode stayed off. Pass means drifted from 293.841 to 301.846 ms, so this small difference does not establish a meaningful speedup. Full report: `out/iphone-validation/controlled-copy-replay/comparison.json`.

## Resize-only replay candidate

Replay now offers an Image resize test alongside the previous Tensor copy test. The resize candidate processes RGB channels together within each filter tap and uses buffer pointers inside the two resampling passes. It preserves the same integer weights, tap order per channel, rounding, clipping, horizontal/vertical pass order, and normalization. The validated optimized implementation is now enabled in live camera preprocessing (`prepare` passes `optimizedResize=true`). The original path remains available as A in the replay test.

For the Image resize replay, A uses the original resampling loops and B uses the candidate. Tensor-copy behavior is fixed to the same setting in all passes, as are models, compute placement, inputs, and memory state. Results use the `resize-replay-` prefix and `test=resize ABBA`, keeping them separate from the copy experiment. `ImageCheck` requires exact old/new normalized inputs for five synthetic geometries; `ReplayCheck` requires exact masks across all 72 replay measurements. The controlled replay result and subsequent live enablement are recorded below.

Controlled iPhone resize replay: original mean preprocessing 35.657 ms versus candidate 20.034 ms (43.82% reduction); total 305.054 versus 290.661 ms (4.72%, 14.393 ms saved). All compared masks were exactly equal and Low Power Mode was off. The last A pass warmed to fair; both B passes were nominal and faster than the first nominal A pass as well. These are one-clip replay results; the candidate was subsequently enabled for live tracking after the user approved promotion; live-camera measurements are pending. Report: `out/iphone-validation/controlled-resize-replay/comparison.json`.

Live resize enablement changes only the `prepare` call to select the already validated optimized resize. The five-geometry exact-input checks passed again, including the BGRA row-stride/channel-order check through `prepare`. Models and GPU placement remain unchanged. See `LIVE_RESIZE_RESULTS.json` for this build’s source hashes.

Optimized live resize recorded 120 frames without errors at 2.70 updates/s, median preprocessing 23.90 ms and total 341.89 ms. A newly retrieved pre-change nominal/fair run had 2.74 updates/s, preprocessing 38.75 ms and total 348.60 ms. Thus preprocessing fell 38.3%, but live throughput did not clearly improve; total latency fell about 1.9%. The user reported that masks still looked good. See `out/iphone-validation/live-resize-first-run/comparison.json`; these separate live runs are less controlled than replay.

## Direct input-buffer replay candidate

Optimized resizing remains enabled for live camera tracking. The new Input buffer experiment keeps that resize optimization enabled in both A and B, with identical tensor-copy behavior, model placement, and memory state. A normalizes into a temporary Float array and copies it into MLMultiArray. B writes the same per-channel arithmetic directly into MLMultiArray, respecting its strides. This removes the intermediate 12 MiB float array, its copy, and the finite-value scan for these outputs (the normalization of UInt8 pixels by fixed nonzero constants is finite by construction).

The direct path was initially replay-only and is now enabled in live `prepare` after the controlled replay and user approval. Results use `input-buffer-replay-` and `test=input-buffer ABBA`. ImageCheck compares original, optimized-resize, and direct-input tensors exactly against the same Pillow fixtures. ReplayCheck requires all 72 masks to match exactly. Device speed is pending the new replay.

Controlled input-buffer replay: preprocessing mean 18.799 → 17.332 ms (7.8% lower), total 292.188 → 288.474 ms (1.27% lower). All compared masks were exactly equal, all temperature samples nominal, and Low Power Mode off. Both B passes beat both A passes, but some total-time difference comes from unchanged stages, so do not attribute the full 3.71 ms saving to input buffering. Candidate was subsequently approved for live enablement; live FPS benefit is pending measurement. Report: `out/iphone-validation/controlled-input-replay/comparison.json`.

Live direct-input enablement sets `directInput=true` in camera `prepare`, keeping `optimizedResize=true`. Exact five-geometry tests and the BGRA stride/channel-order check passed with this route enabled. Models, compute placement, and memory history are unchanged. Source record: `LIVE_INPUT_RESULTS.json`.

Live direct-input test: 120 frames without errors, 2.89 updates/s versus 2.70 before; median preprocessing 21.13 versus 23.90 ms and total 335.84 versus 341.89 ms. Low Power Mode was off in both, but the new run had more nominal-temperature frames (77 versus 54), so the ~7% update-rate increase cannot be attributed solely to buffering. The user reported masks still look good. Full report: `out/iphone-validation/live-input-first-run/comparison.json`.
