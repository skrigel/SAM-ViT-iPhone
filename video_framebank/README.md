# Video tracking with a frame bank: EfficientViT-SAM-L0 + memory

The app's model, EfficientViT-SAM-L0, segments one image at a time. For video, this adds a **frame bank**: a memory
of the last few frames that the next frame attends to. That gives the model temporal memory of the object, which the
app currently approximates with box feedback, motion prediction and re-ID. We use the memory modules from
[EdgeTAM](https://github.com/facebookresearch/EdgeTAM) (a small SAM 2) unchanged and keep L0 frozen. The only new
weights are three small adapters (0.89M params, 3.6 MB) that translate L0's features into what EdgeTAM's memory expects.

```
frame ──► EfficientViT-SAM-L0 encoder @512 (frozen, same weights as the app)
            │  stage0 (256²) · stage1 (128²) · SAM embedding (64²)
            ▼
          3 adapters a4 / a8 / a16   ← the only trained weights (weights/stage_a_adapters.pt)
            ▼
          EdgeTAM memory attention ◄── frame bank: last 6 frames + the prompt frame (int8 OK)
            ▼
          EdgeTAM mask decoder ──► mask ──► EdgeTAM memory encoder ──► pushed into the frame bank
```

Photos are unaffected: a single image should keep going through EfficientViT-SAM's own decoder, as in the app today.

## Results (all measured)

DAVIS 2017 val, J&F (0-100, higher is better; J = mask IoU, F = boundary accuracy).

| | Params | DAVIS J&F, mask start | DAVIS J&F, box start |
|---|---|---|---|
| App model, no memory (box feedback + motion + re-ID) | 34.8M | n/a | 58.9 (Keta's harness) |
| **This model, int8 frame bank** | 44.7M | **78.4** | **77.2** (Keta's harness), 74.7 (standard) |
| EdgeTAM (reference) | 13.9M | 86.1 | 82.6 |

- The app's motion prediction and re-ID **hurt** this model in Keta's harness (77.2 → 70.9), so leave them off.
- Speed: 29 FPS end to end on an L40S GPU, and about 416 ms/frame in PyTorch on an M1 Pro GPU (not optimized, not Core ML).

## 1. Set up (once)

```bash
cd video_framebank
python3 -m venv venv && source venv/bin/activate
bash setup.sh
```

`setup.sh` clones EdgeTAM and EfficientViT into `third_party/` at the commits we used, applies a one-line EdgeTAM
patch (needed on Apple GPUs), downloads both public checkpoints (EdgeTAM 56 MB, L0 139 MB) and installs the packages.
Tested from a clean Python 3.12 venv on macOS (Apple GPU); Linux with CUDA uses the same steps.

## 2. Track a video

One box per object on the first frame (pixels, `x0,y0,x1,y1`):

```bash
python track_video.py --video my_clip.mp4 --box 120,60,380,420 --box 400,100,520,300 --out out/my_clip --mem_int8
```

Or start from a first-frame mask PNG (pixel value = object id, 0 = background; DAVIS annotations work as is):

```bash
python track_video.py --video path/to/frames_dir --mask0 path/to/00000.png --out out/clip --mem_int8
```

Outputs `out/clip/masks/*.png` (one per frame) and `out/clip/overlay.mp4` (needs `ffmpeg` on PATH). `--video` can
be an .mp4 or a folder of `00000.jpg, 00001.jpg, ...`. Device is picked automatically (CUDA > MPS > CPU), or pass
`--device`. `--mem_int8` stores the frame bank as int8 instead of float. It scored the same in our tests (78.4 vs 78.1 in float);
the float bank for 3 objects measured 3.6 MB on the Mac.

## 3. Reproduce the DAVIS number (CUDA GPU)

```bash
mkdir -p data && cd data
curl -LO https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip && unzip -q DAVIS-2017-trainval-480p.zip && cd ..
python final_eval.py --variant l0 --weights weights/stage_a_adapters.pt --mem_int8 \
    --davis data/DAVIS --only davis --out runs/eval_stage_a
```

Expect `davis17_val_JF` ≈ 78.4 in `runs/eval_stage_a/results.json` (a few minutes on an L40S). `--variant edgetam`
without `--weights` evaluates EdgeTAM itself (86.1). Add `--only speed` for encoder latency.

## 4. Retrain the adapters (optional)

The adapters are trained by feature distillation: make L0 + adapters reproduce EdgeTAM's own encoder features on
unlabeled SA-1B images. No masks or video are needed.

```bash
# SA-1B: request the link list at https://ai.meta.com/datasets/segment-anything-downloads/, download some shards
# (we used 16, about 180k images) into data/sa1b/ as sa_xxxxxx.tar or extracted sa_*.jpg.
torchrun --nproc_per_node=2 stage_a.py --sa1b data/sa1b \
    --ckpt third_party/EdgeTAM/checkpoints/edgetam.pt --out runs/stage_a --epochs 2 --batch 16
```

Our run: 2 epochs, 2 GPUs × batch 16, 5664 steps, about 25 minutes on 2× L40S. It saves `best.pt` (by validation
loss) and `last.pt` and resumes automatically. Point `--weights` at `runs/stage_a/best.pt` to use it.

## Files

| file | what |
|---|---|
| `track_video.py` | run the tracker on any video (start here) |
| `l0_edgetam.py` | the model: `L0FPNEncoder` (L0 + adapters) swapped into EdgeTAM |
| `final_eval.py` | DAVIS / COCO / speed evaluation; `build()` constructs the model, including int8 frame bank |
| `stage_a.py`, `tar_data.py` | adapter training on SA-1B |
| `common.py`, `data.py` | EfficientViT-SAM loading and dataset helpers |
| `weights/stage_a_adapters.pt` | trained adapters (L0 and EdgeTAM weights come from their public checkpoints) |
| `edgetam_mps.patch` | `view` → `reshape` in EdgeTAM's perceiver so it runs on Apple GPUs |
| `setup.sh` | clone dependencies, download checkpoints, install packages |

## Notes for putting it on the iPhone

- The L0 encoder is byte-for-byte the app's encoder, so the existing Core ML encoder (including its quantized versions) can be reused.
  New per frame: the adapters, EdgeTAM's memory attention, memory encoder and decoder (about 10M params, 4.6 MB at int8).
- These extra modules have **not** been exported to Core ML yet. That export, plus iPhone latency measurements, is the remaining work.
- `final_eval.py --variant l0 --only coco` scores single images through the tracker's decoder (COCO box 79.0 / one-click 50.2).
  That is lower than L0's own decoder (80.5 / 58.9), which is why photos should stay on the app's existing path.
