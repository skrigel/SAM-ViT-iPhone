# Tracking experiments

Raw numbers for every run are in `results/<tag>/`.

## Summary

- **Tracking went from 49.4 to 58.9 J&F** on DAVIS with two additions, both now in the app:
  **motion prediction** (+6.6) and **re-identification** (+2.9).
- **Decoder on `.cpuAndGPU`** (instead of `.all`) fixed the speckled, leaking masks on the phone.
- **The ANE-safe encoder loses nothing on video** (55.9 vs 56.0 on GPU). The stock encoder on the Neural Engine
  is unusable (7.7).
- **Encoding less often is expensive:** 58.9 at every frame vs 41.7 at every 4th, even with both additions.
- **Didn't help:** tracker guards, bigger margins, the previous mask as a hint, camera-motion compensation,
  shifting the old embedding.

## Setup

The app remembers only a box between frames. Each frame, SAM segments what's inside the box, and the
mask's bounding box (+2% margin) becomes the next box.

`eval_davis.py` runs that exact loop (same models, same rules, ported from Swift) on **DAVIS 2017 val**:
30 videos and 61 objects, each with a hand-drawn outline in every frame. It starts from the box around the
first-frame outline.

- **J&F** (0–100): mask overlap plus edge accuracy. For scale, SAM 2 gets ~90.
- **Lost**: % of frames where the mask covers less than half the object.

Models: stock `SAMImageEncoder` and `SAMPromptDecoderFixed`, both on the GPU.

## 0. Speckled masks on the phone

- **Symptom:** the mask started correct, then picked up specks, spread onto the shadow and grew.
- **Fix:** decoder `.all` → `.cpuAndGPU`. With `.all` it can run on the Neural Engine, whose masks agree with
  the correct ones only 74% of the time in the worst case (99.9% on GPU, per the research branch).
- **Cost:** none (~1.6 ms on GPU).

## 1. Baseline (app as committed)

| Encoder runs | J&F | Lost |
|---|---|---|
| every frame | **49.4** | 52% |
| every 2nd | 44.4 | 58% |
| every 4th | 36.1 | 68% |

- **Which mask:** always using mask 0 instead of the most confident mask was 3–5 points worse. Keep the current rule.
- **Best videos:** car-shadow 97.5, car-roundabout 97.0, blackswan 96.1.
- **Worst videos:** drift-chicane 3.4, drift-straight 9.4, scooter-black 12.5. These are fast objects, or objects that change size quickly.
- **SAM itself is fine:** on the first frames, masks match the real outlines at 94–96%. The weak point is the tracking loop.

## 2. Tracker guards (didn't work)

Change in J&F versus the committed app (negative = worse):

| Guard | What it does | every frame | every 2nd | every 4th |
|---|---|---|---|---|
| Largest blob | Box from the biggest mask piece only | −4.6 | | |
| Drop specks | Ignore pieces under 10% of the biggest | −3.6 | −4.4 | −1.6 |
| Size limit | Box stays 0.25–2× the drawn box | −1.7 | | |
| Jump check | Reject big centre jumps | 0 | | |
| Encoded frames only | Move the box only when the encoder ran | 0 | −3.4 | −1.3 |
| All four (excl. specks) | | −4.8 | −4.2 | −0.7 |

**Why they hurt:**
- **Real objects often come out in several pieces** in the low-res mask (limbs, thin frames, partly hidden riders). Dropping pieces shrinks the box.
- **Objects legitimately change size,** so size limits freeze the box.
- **Updating less often removes the margin's extra room.**

**Lesson:** anything that makes the box smaller or slower to move hurts. The static can was not a typical case.

## 3. Bigger margin and motion prediction

- **Margin:** how much the box grows around the mask each frame (app: 2%).
- **Motion prediction:** shift the box by the object's recent velocity before asking SAM, so it sits where the
  object is going. The velocity is smoothed over frames and damped when tracking fails.

| | every frame | every 4th |
|---|---|---|
| App as committed (2% margin) | 49.4 | 36.1 |
| 5% margin | 47.6 | 36.7 |
| 10% margin | 37.8 | 32.9 |
| 20% margin | 30.9 | 28.6 |
| **Motion prediction, 2% margin** | **56.0** | **37.7** |
| Motion prediction, 5% margin | 49.1 | 37.1 |

**Motion prediction works:** +6.6 J&F when encoding every frame. Frames lost drop from 52% to 44%,
and 30 of 61 objects improve while 18 get worse. At every 4th frame the gain is small (+1.6), because the velocity is only
measured every 4 frames.

**A bigger margin hurts.** A looser box takes in background, so SAM segments something bigger, and the loop
amplifies it. SAM wants a **tight box in the right place**: motion prediction moves the box without
loosening it.

**Refined lesson:** the box falls behind the object, and the fix is to move it, not enlarge it.

## 4. Small margins, velocity settings

| Margin (with motion prediction) | 0% | 1% | **2%** | 5% | 10% |
|---|---|---|---|---|---|
| every frame | 36.2 | 47.6 | **56.0** | 49.1 | 36.0 |

- **2% is a sharp optimum.** With no margin the box can only shrink, since the mask rarely reaches the box's very
  edge. Too much margin takes in background.
- **Velocity settings:** smoothing 0.5 and decay-on-failure 0.7 (the defaults) are best (56.0). Removing the decay
  costs 2–6 points: slowing the box after a failure matters.

## 5. Previous mask as a hint (didn't work)

The decoder was re-exported with SAM's mask input (`export_mask_decoder.py`, 100% agreement with PyTorch). Each
frame gets the last trusted mask, shifted by the predicted motion.

| | every frame | every 4th |
|---|---|---|
| Motion prediction | **56.0** | **37.7** |
| + mask hint | 46.3 | 35.3 |

**Why:** SAM was trained to refine a mask of *the same image*. A mask from the previous frame is slightly out of
place, SAM trusts it too much, and the error is carried forward.

## 6. Camera motion and embedding shift (didn't work)

- **Camera motion:** estimate how the whole image moved (phase correlation, the Python stand-in for the app's Vision
  registration) and shift the box by it, measuring the object's velocity relative to the scene.
- **Embedding shift:** on skipped frames, shift the cached embedding by the camera motion instead of reusing it unchanged.

| | every frame | every 2nd | every 4th |
|---|---|---|---|
| Motion prediction | **56.0** | **47.7** | **37.7** |
| + camera motion | 50.8 | 44.4 | 35.7 |
| + embedding shift | 56.0 | 47.5 | 37.3 |

**Why:** in DAVIS the camera usually pans to follow the object, and big moving objects dominate the image. The
"global motion" estimate mixes the two and corrupts the velocity. A phone's gyroscope measures camera rotation
directly, so it might do better, but there's no evidence for it here.

## 7. Re-identification (works)

- **Fingerprint:** on the first frame, average the encoder's 256-number features over the object's mask.
- **Check:** each frame, compute the same for the new mask. If it's too different (cosine below a
  threshold), reject the mask.
- **Search:** after 3 failures in a row, compare the fingerprint with every cell of the 64×64 grid, re-prompt at
  the best match, and keep the result if it looks like the object.
- **Adapt:** the fingerprint follows slow changes (10% per accepted mask).

| Threshold | every frame | every 2nd | every 4th | Lost |
|---|---|---|---|---|
| none (motion prediction only) | 56.0 | 47.7 | 37.7 | 44% |
| 0.7 | 58.1 | | 41.1 | 41% |
| 0.8 | 59.7 | | 42.4 | 40% |
| 0.9 | 59.1 | | 41.3 | 41% |
| **0.8, as in the app** | **58.9** | **51.3** | **41.7** | **40%** |

- **The threshold sweep** kept the old velocity history after a recovery, so the first velocity update afterwards
  jumped toward the recovered position.
- **The app (last row)** restarts motion from the recovered position, which is cleaner and 0.8 lower. The
  difference is small. Keeping the jump could be tried as a variant.
- At 0.8 (sweep), 15 objects improve and 7 get worse. It helps more at every 4th frame, where there's more chance to
  drift onto something else.

## 8. Encoders on video

| Encoder, chip (with motion prediction) | every frame | every 4th | Lost |
|---|---|---|---|
| Stock, GPU (app default) | 56.0 | 37.7 | 44% |
| **ANE-safe (`SAMImageEncoderANE`), Neural Engine** | **55.9** | **37.5** | 43% |
| Stock, Neural Engine | 7.7 | 9.5 | 99% |

- **The research branch's fix holds on video.** The Neural Engine can be used with no loss in tracking.
- **Never run the stock encoder on the Neural Engine** (`.all` or `.cpuAndNeuralEngine`).
- The ReLU student isn't in the repo, so it wasn't tested.

## 9. Real time: what happens when the phone is slow

DAVIS played at its real 24 fps (a new frame every 42 ms). Frames that arrive while the phone is still busy are
dropped, as the camera does, and every frame is scored against the mask on screen at that moment. Decoder fixed at
5 ms; encoder time varied. Phone times still to be measured (`phone_timings.py`).

| Encoder time per frame | Original tracker | **Motion + re-ID (app)** | Lost (app) |
|---|---|---|---|
| no time limit (offline, section 7) | 49.4 | **58.9** | 40% |
| 10 ms (Emira's ReLU encoder on the Neural Engine, Mac) | 45.3 | **52.9** | 46% |
| 25 ms (about the Mac GPU encoder) | 45.3 | **52.9** | 46% |
| 50 ms | 33.0 | **37.4** | 67% |
| 100 ms | 27.7 | **30.4** | 73% |

- **There is a cliff at the camera's frame interval.** While encode + decode fits in 42 ms, nothing is dropped and
  the only cost is that the mask on screen is one frame old (58.9 → 52.9). Past it, frames are dropped, the object
  moves further between processed frames, and the box falls behind: 37.4 at 50 ms.
- **Speed matters as much as any tracking trick.** Going from 50 ms to 25 ms is worth +15.5, more than motion
  prediction and re-ID together.
- Motion + re-ID helps at every speed (+2.7 to +7.6).
- At 24 fps the frame bank (93 ms per frame on a Mac) would be well past the cliff, unless the phone is much faster.

## Status (in the app, uncommitted on `vary-encoding`)

| Change | File | Default |
|---|---|---|
| Decoder on `.cpuAndGPU` | `RunView.swift` | on |
| Motion prediction (`predictMotion`) | `FrameWorker.swift` | on |
| Re-identification (`reidentify`, threshold 0.8) | `FrameWorker.swift`, `Segmenter.swift` | on |

Both tracking features have switches at the top of `FrameWorker`, for comparing on the phone.

## Next

1. **Test on the phone:** compare with and without motion prediction and re-identification by hand.
2. **Measure on the iPhone:** record a run in the app, then `python3 video_eval/phone_timings.py --device "<iPhone>"`
   prints the latencies and the real-time command (section 9).
3. **Stride:** every-4th-frame encoding still costs 17 points. Worth trying the app's adaptive stride in the simulation.

## Reproduce

```sh
PY=../efficientvit/.venv/bin/python
$PY video_eval/eval_davis.py --tag baseline --trackers old,guarded --strides 1,2,4 --select argmax,mask0
$PY video_eval/eval_davis.py --tag ablation_s1 --strides 1 \
    --trackers old,guarded,guarded-noanchor,guarded-nojump,guarded-noblob,old+blob,old+anchor,old+jump
$PY video_eval/eval_davis.py --tag ablation_specks_enconly --strides 1,2,4 --trackers old,old+specks,old+enconly
$PY video_eval/eval_davis.py --tag margin_motion --trackers old,old+motion --margins 0.02,0.05,0.1,0.2 --strides 1,4
$PY video_eval/eval_davis.py --tag small_margin_motion --trackers old+motion --margins 0,0.01,0.02 --strides 1,4
$PY video_eval/eval_davis.py --tag velocity_tuning --trackers old+motion --strides 1 --v_smooths 0.3,0.5,0.8,1.0 --v_decays 0.5,0.7,1.0
$PY video_eval/export_mask_decoder.py --efficientvit ../efficientvit --out video_eval/models/SAMPromptDecoderMask.mlpackage
$PY video_eval/eval_davis.py --tag maskhint --decoder video_eval/models/SAMPromptDecoderMask.mlpackage \
    --trackers old+motion,old+motion+maskhint --strides 1,4
$PY video_eval/eval_davis.py --tag cam_embshift --strides 1,2,4 \
    --trackers old+motion,old+motion+cam,old+motion+embshift,old+motion+cam+embshift
$PY video_eval/eval_davis.py --tag reid --trackers old+motion+reid --reid_taus 0.7,0.8,0.9 --strides 1,4   # before the recovery fix
$PY video_eval/eval_davis.py --tag reid_final --trackers old+motion+reid --reid_taus 0.8 --strides 1,2,4
# encoders: ANE-safe model extracted from the research branch into video_eval/models/
git archive origin/model-side/fp16-ane-and-coreai iPhone-SAM-ViT/Models/SAMImageEncoderANE.mlpackage \
    | tar -x -C video_eval/models --strip-components 2
$PY video_eval/eval_davis.py --tag enc_ane_safe --encoder video_eval/models/SAMImageEncoderANE.mlpackage \
    --encoder_unit ane --trackers old+motion --strides 1,4
$PY video_eval/eval_davis.py --tag enc_stock_on_ane --encoder_unit ane --trackers old+motion --strides 1,4
for e in 10 25 50 100; do $PY video_eval/eval_davis.py --tag realtime_enc$e --trackers old,old+motion+reid \
    --reid_taus 0.8 --strides 1 --fps 24 --enc_ms $e --dec_ms 5; done
```

Trackers: `old` = committed app, `guarded` = four guards. Toggle with `+name` / `-noname`
(`blob`, `anchor`, `jump`, `enconly`, `specks`, `motion`, `cam`, `embshift`, `maskhint`, `reid`).
