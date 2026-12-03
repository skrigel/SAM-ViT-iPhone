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
3. **Pending: full DAVIS score of the Core ML pipeline.** The Python mirror will run on all of DAVIS 2017 val (box start);
   the PyTorch reference for that protocol is 70.4 J&F. On dogs-jump it tracks all 3 dogs, with mean IoU 0.87–0.95 against
   EdgeTAM's masks.

## Test on the phone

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

## Compressed models (branch `video/attention-optimization`)

**Params → Tracker → Model** picks one of three trained model sets. Each set is EfficientViT-SAM-L0 + memory.

| Model | Memory attention | Adapters | DAVIS J&F, box start | Mac ms/frame (M1 Pro, GPU) |
|---|---|---|---|---|
| Full | 2 layers, softmax | original | 77.2 | 88 |
| **Sparse** (default) | 1 layer, self-attention in 8×8 windows + attention sinks | slim | 76.5 | ~51 |
| Pooled | 1 layer on 2×2-pooled queries | slim | 72.2 | ~44 |

**Encoder on Neural Engine** (sparse and pooled only): their encoders include Emira's fixes (ExpForm GELU, K-scaled
LiteMLA, linear-op resize), so they are correct on the Neural Engine. On the Mac their features match PyTorch at
cosine 0.9994 on the Neural Engine, against 0.64 for the stock export. The rest stays on the GPU. On the M1 Pro the
Neural Engine encoder is slower than the GPU (about 42 vs 27 ms); on the iPhone 17 Pro the app's own encoder was
17.6 vs 15.7 ms at about 29% less energy, so the phone may differ.

Checked on the Mac in the real Swift tracker (`sam_quant/video/coreml/swiftcheck`, DAVIS dogs-jump, mask IoU against
the full PyTorch model):
- sparse: 0.877 on the GPU, 0.877 with the encoder on the Neural Engine;
- pooled: 0.842 and 0.841;
- full: 0.881.

**Two tracker fixes on this branch** (`FrameBankTracker.swift`):
- the memory encoder now has its own compute units (`memoryEncoderUnits`, GPU). Before, it followed the image encoder,
  and it is still wrong on the Neural Engine;
- when the encoder runs on the Neural Engine, its outputs are byte-copied before going to the GPU models. Passing them
  straight through gave garbage masks (IoU 0.015).

### What would help most for the poster (iPhone 17 Pro)

For each of Full, Sparse and Pooled with the GPU encoder, plus Sparse with the encoder on the Neural Engine: the same
scene, 60–90 s, frame-bank memory on, Release build.
- The HUD's frames/s and the `frames` signposts (`encode`, `memory_attention`, `decode`, `memory_encode`) via the
  xctrace command above.
- If possible, the Power Profiler energy per frame.

The run-config CSV records the model (`FrameBank-sparse` etc.) and the encoder units.
