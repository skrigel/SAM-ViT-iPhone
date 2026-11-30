# video_eval: tracking accuracy on DAVIS 2017

Scores the app's full tracking loop (encoder, decoder, box update, stride) on real videos with hand-labelled
masks. COCO (in `research/`) tests single photos with a perfect box. This tests whether tracking holds up over time.

## Setup

```sh
# DAVIS 2017 train/val, 480p (~800 MB). Kept outside the repo.
mkdir -p ../data && cd ../data
curl -LO https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
unzip DAVIS-2017-trainval-480p.zip && rm DAVIS-2017-trainval-480p.zip
cd -
```

Python: any environment with `coremltools numpy pillow opencv-python` (e.g. `../efficientvit/.venv`).

## Run

```sh
PY=../efficientvit/.venv/bin/python
# quick check, 2 videos
$PY video_eval/eval_davis.py --tag quick --videos dog,bike-packing --max_frames 30
# full grid: both trackers x strides x mask rule (~15 min on an M2)
$PY video_eval/eval_davis.py --tag baseline --trackers old,guarded --strides 1,2,4 --select argmax,mask0
# another encoder / compute unit
$PY video_eval/eval_davis.py --tag ane_encoder --encoder path/to/SAMImageEncoderANE.mlpackage --encoder_unit ane
# real-time: drop frames like the phone does, using latencies measured on the iPhone
$PY video_eval/eval_davis.py --tag realtime --fps 24 --enc_ms 20 --dec_ms 3
```

Results land in `results/<tag>/`: `summary.md` (the table), `per_object.csv`, `per_frame.json` (IoU per frame).

## Reading the numbers

- **J**: mean mask IoU. **F**: edge accuracy. **J&F**: their mean, the headline number (DAVIS convention:
  first and last frame excluded, averaged per object, then over objects).
- **frames lost**: % of frames with IoU < 0.5.
- Tracker `old` = `vary-encoding` as committed. `guarded` = largest-blob box, size limits against the drawn
  box, centre-jump check, box updated only on encoded frames.
- Box-prompt tracking with no memory of the object's appearance scores well below video models like SAM 2
  (~90 J&F). Compare settings against each other, not against those.

## Keep it in sync

`Tracker` and `render` in `eval_davis.py` are line-by-line ports of `FrameWorker.swift` / `Segmenter.swift`.
If the Swift tracking rules change, change them here too, or the scores stop describing the app.

Differences from the app: stride counts processed frames, while the app uses a time deadline (the same
thing at a steady frame rate); the adaptive stride is not simulated; the camera drops frames only with `--fps`.
