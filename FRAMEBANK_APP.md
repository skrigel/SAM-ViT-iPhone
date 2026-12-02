# Frame-bank tracker in the app: how to test on an iPhone

This branch (`video/framebank-app`, built on `profiling`) adds a **frame-bank memory tracker** as a switch in the app:

> EfficientViT-SAM-L0 encoder (frozen) → 3 trained adapters → EdgeTAM memory attention → SAM 2 mask decoder, plus a
> memory encoder that writes each frame into a per-object bank (prompt frame + 6 recent frames + 16 object pointers).

When the switch is off, the app behaves exactly as on `profiling`.

## What changed

| File | Change |
|---|---|
| `iPhone-SAM-ViT/FrameBankTracker.swift` | New: loads the 5 Core ML models, keeps the bank, runs one frame. |
| `iPhone-SAM-ViT/Models/FrameBank/` | New: `FBEncoder`, `FBPromptDecoder`, `FBMemAttention`, `FBDecoder`, `FBMemEncoder` (FP16 mlpackages, about 100 MB) + `FrameBankConstants.json`. |
| `FrameWorker.swift` | When frame-bank mode is on: every frame goes to the tracker. The drawn box starts the track; drawing a new box restarts it. Box feedback, motion prediction, re-ID and stride are skipped. |
| `RunView.swift`, `ParamsView.swift` | **Params → Tracker → Frame-bank memory** toggle, with a load status line. The run config's encoder name becomes `FrameBank-L0+adapters+EdgeTAMmemory`, so telemetry CSVs tell the two modes apart. |
| `Signposts.swift` | Two new `frames` intervals, `memory_attention` and `memory_encode`, next to the existing `encode` and `decode`. |

All stages run on CPU+GPU by default. On the Neural Engine, both encoders give wrong FP16 outputs: cosine 0.68 / 0.65
against PyTorch, the same problem as the app's L0 encoder.

## Correctness (checked on a Mac)

1. **Each Core ML model matches PyTorch** on real mid-video tensors:
   - memory attention: cosine 0.9999998;
   - decoder: masks agree on 99.99% of pixels;
   - memory encoder: cosine 0.99995;
   - encoder: cosine 0.998, the difference coming from the bicubic → bilinear change the app's own export also makes.
2. **The Swift code matches the Python reference.** `FrameBankTracker.swift`, compiled into a Mac command-line tool,
   gives **pixel-identical masks** to the Python mirror of the same algorithm (`sim_app_davis.py`) on all 66 frames of
   DAVIS dogs-jump.
3. **On DAVIS, in Swift, on an M2 Mac** (`framebank_check/`, after the fix below): the tracked box overlaps the
   ground truth by 0.91–0.98 on 10 single-object videos (blackswan, breakdance, camel, cows, dance-twirl, dog,
   drift-straight, goat, libby, parkour), also at 1920x1080, in portrait and with every 3rd frame dropped.
   **Both car videos fail** (car-roundabout 0.01, car-shadow 0.02); see open issues.
4. **Pending: full DAVIS score of the Core ML pipeline.** The Python mirror will run on all of DAVIS 2017 val (box start);
   the PyTorch reference for that protocol is 70.4 J&F. On dogs-jump it tracks all 3 dogs, with mean IoU 0.87–0.95 against
   EdgeTAM's masks.

## Fixed: NaN masks from an uncleared memory bank (Dec 2)

**Symptom on the iPhone:** the mask did not follow the object, and was sometimes the inverse of it. In the run CSV the
`iou` column (object visibility) was exactly 0.5702 on every tracked frame, and 1.0 every 5–6 frames.

**Cause:** `fillBank` sets the mask of empty rows to -1e4 but never wrote their `memory` / `memory_pos` values, and an
`MLMultiArray` is not zeroed when allocated. On the first tracked frames most of the 3648 rows are empty and held
leftover bytes (up to 5e37, and NaN). The mask only zeroes an empty row's attention weight, and 0 × NaN (or × inf after
the FP16 cast) is still NaN, so `pix_feat_with_mem` was all NaN. NaN logits give object score 0.2825 →
sigmoid 0.5702 and an empty mask. The 1.0 frames were probably ones where the leftover bytes happened to be finite,
so attention worked on a bank partly filled with garbage; that would also explain masks that looked like the inverse
of the object.

On an M1 Pro the fresh allocation happened to be zero, so the earlier checks passed. On an M2 Mac and the iPhone it is not.

**Fix:** `fillBank` clears `memory` and `memoryPos` before filling them (4 lines).

**Not a fix (tried and reverted):** with the image encoder on the CPU, the cars tracked. But compared with PyTorch, its
`vision_feats` are wrong on the CPU (cosine 0.76–0.92) and right on the GPU (0.997), so the cars tracking there was
luck. `FBEncoder` stays on the GPU.

## Open issues

1. **Cars are lost immediately.** car-roundabout and car-shadow: the start frame and the first tracked frame are
   fine, then from the second tracked frame (when the first recent frame enters the bank) the object score goes
   negative and stays negative, so the mask is empty. It happens with every model on the GPU and with memory
   attention or the decoders on the CPU, so it is not one model's precision. Worth checking in `sim_app_davis.py`
   and PyTorch on car-roundabout: if PyTorch also loses it, it's the model; if not, something in the Swift bank
   differs.
2. **Speed on the iPhone 17 Pro** (Debug build, one run): encoder ~60 ms, memory attention + decoder + memory
   encoder ~85 ms, so 4–5 frames per second. Measure again in a Release build: Debug turns off Swift optimization,
   which is why "maskbox" (`floats()` plus rendering) took ~65 ms.

## Test on the phone

**Use a Release build for any timing** (Product → Scheme → Edit Scheme → Run → Build Configuration → Release).

1. Open `iPhone-SAM-ViT.xcodeproj`, pick your team under Signing, and run on the iPhone. The deployment target is 26.6;
   Xcode 26.3 warns, as on `profiling`.
2. In the app: **Params → Tracker → Frame-bank memory** on. Wait for Status to read `on (loaded in … ms)`. The first
   load compiles the models and can take several seconds.
3. Go to the camera tab and draw a box around an object. The mask should follow it, including after it is briefly
   hidden. The HUD's "enc" is the encoder; "decode" is memory attention + decoder + memory encoder.
4. Compare with the switch off (the current app pipeline) on the same scene.

## Profile it (Sasha's command, from the "Profiling Things" tab)

With the app running and foregrounded, the switch on and a box drawn:

```sh
xcrun xctrace record --device <udid> --template 'Power Profiler' \
    --instrument 'os_signpost' --instrument 'Points of Interest' --instrument 'Core ML' \
    --instrument 'Neural Engine' --instrument 'GPU' --instrument 'Thermal State' \
    --time-limit 2m --output profiling/traces/framebank.trace --attach 'iPhone-SAM-ViT'
```

Then record the same scene with the switch off for the baseline. The per-frame stages show up as `encode`,
`memory_attention`, `decode` and `memory_encode` on the `frames` signpost track. `profiling/export_trace_tables.sh`
exports them as on `profiling`.

For reference, the same models on an M1 Pro Mac (Core ML, median ms/frame) measured:

- **Frame bank, all GPU:** 93.3 ms (encoder 47.5, memory attention 27.4, decoder 8.9, memory encoder 7.8).
- **Current app pipeline:** 31.0 ms (encoder 24.4, decoder 6.5).

The iPhone numbers are what we need for the poster.

## Rebuilding the models

`sam_quant/video/coreml/export_app_models.py` lives in Sophia's tree, not this repo. It needs the adapter weights from the
`video/framebank` branch (`video_framebank/weights/stage_a_adapters.pt`) and EdgeTAM.
