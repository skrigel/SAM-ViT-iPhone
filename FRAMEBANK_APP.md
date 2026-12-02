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
4. **Full DAVIS 2017 val score of the Core ML pipeline, run in Swift: 70.0 J&F** (61 objects, box start), against
   70.4 for the PyTorch reference on the same protocol. So the app's port is faithful. See "DAVIS results" below.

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

## DAVIS results: frame bank vs the app's current tracker

`framebank_check/eval_framebank_davis.py` runs `FrameBankTracker.swift` with the app's Core ML models on all of DAVIS
2017 val and scores it with `video_eval/eval_davis.py`'s own J and F code, so the two trackers compare directly. The
real-time rows play DAVIS at 24 fps (a new frame every 42 ms): a frame that arrives while the phone is still busy is
dropped, and each frame is scored against the mask on screen at that moment. The current tracker's numbers are from
`video_eval/EXPERIMENTS.md` (sections 7 and 9; encoder time plus 5 ms decoder).

| Time per processed frame | Current tracker (motion + re-ID) | Frame bank |
|---|---|---|
| no limit (offline) | 58.9 | **70.0** |
| 10–25 ms | 52.9 | |
| 50 ms | 37.4 | **47.8** |
| 100 ms | 30.4 | **39.9** |
| 150 ms | | 34.2 |

- **At the same speed the frame bank is 10 points better.** Offline it is +11.1, and lost frames drop from 40% to 27%.
- **But it is much slower.** On an M2 Mac it takes 154 ms per frame (encoder 74, memory attention 62, memory encoder
  11, decoder 6), against 31 ms for the current pipeline (M1 Pro). That puts it at about 34 J&F in real time, below the
  current tracker's ~53 if the phone keeps encode + decode under the 42 ms frame interval.
- **For the frame bank to win in real time it needs to get under ~50 ms per frame**: memory attention and the
  encoder are where the time goes.
- Worst objects offline: car-roundabout 1.3, car-shadow 2.6, motocross-jump/1 6.4, dogs-jump/2 7.1,
  scooter-black 8.3.

Reproduce (about 45 min offline on an M2, less in real time since frames are skipped):

```sh
PY=../efficientvit/.venv/bin/python
$PY framebank_check/eval_framebank_davis.py --tag offline
for c in 50 100 150; do $PY framebank_check/eval_framebank_davis.py --tag rt24_${c}ms --fps 24 --cost_ms $c; done
```

## Open issues

1. **Cars are lost immediately.** car-roundabout and car-shadow: the start frame and the first tracked frame are
   fine, then from the second tracked frame (when the first recent frame enters the bank) the object score goes
   negative and stays negative, so the mask is empty. It happens with every model on the GPU and with memory
   attention or the decoders on the CPU, so it is not one model's precision. Since the Swift pipeline matches the
   PyTorch total (70.0 vs 70.4), PyTorch probably loses the cars too, which would make this the model rather than
   the port. Worth confirming on car-roundabout in `sim_app_davis.py` / PyTorch.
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
