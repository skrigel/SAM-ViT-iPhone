"""DAVIS 2017 val J&F of the app's frame-bank tracker (FrameBankTracker.swift + the Core ML models in the app).

Scored exactly like video_eval/eval_davis.py, so the numbers compare directly with the app's other tracker: same
J and F code, start from the box around each object's first-frame mask, first and last frame excluded, mean per
object then over objects, "lost" = frames with J < 0.5. The Swift tracker itself runs in dump_masks/main.swift.

Real-time mode (--fps, --cost_ms) mirrors eval_davis.py's: a frame that arrives while the previous one is still being
processed is dropped (the tracker never sees it), and each frame is scored against the newest mask finished by then.
The frame bank encodes every frame it processes, so one cost covers it: encoder + memory attention + decoder +
memory encoder.

  PY=../efficientvit/.venv/bin/python
  $PY framebank_check/eval_framebank_davis.py --tag offline
  $PY framebank_check/eval_framebank_davis.py --tag rt_150ms --fps 24 --cost_ms 150
Results: framebank_check/results/<tag>/summary.md, per_object.csv.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "video_eval"))
from eval_davis import f_score, j_score, load_video, mask_box, read_ann  # noqa: E402  same scoring as the app's eval


def processed_frames(n, fps, cost_ms):
    """Frame indices the phone would get to, and for every frame the index of the mask on screen (-1 = none yet)."""
    if fps <= 0:
        return list(range(n)), list(range(n))
    period, cost = 1.0 / fps, cost_ms / 1000
    done, shown, busy_until, pending, current = [], [], -1.0, [], -1
    for i in range(n):
        t = i * period
        while pending and pending[0][0] <= t:
            current = pending.pop(0)[1]
        if t >= busy_until:
            done.append(i)
            busy_until = t + cost
            pending.append((t + cost, i))
            while pending and pending[0][0] <= t:
                current = pending.pop(0)[1]
        shown.append(current)
    return done, shown


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--davis", default=os.path.join(REPO, "..", "data", "DAVIS"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--videos", help="comma-separated subset (default: all of val)")
    ap.add_argument("--fps", type=float, default=0, help="real-time simulation frame rate (0 = off, DAVIS is 24)")
    ap.add_argument("--cost_ms", type=float, default=0, help="real-time sim: frame-bank time per processed frame")
    args = ap.parse_args()

    davis = os.path.abspath(args.davis)
    out = os.path.join(HERE, "results", args.tag)
    os.makedirs(out, exist_ok=True)
    videos = args.videos.split(",") if args.videos else \
        open(os.path.join(davis, "ImageSets", "2017", "val.txt")).read().split()

    # 1. Jobs: one per object, with the frames the tracker gets to see.
    jobs, meta = [], {}
    for video in videos:
        _, adir, names = load_video(davis, video)
        first = read_ann(adir, names[0])
        done, shown = processed_frames(len(names), args.fps, args.cost_ms)
        for obj in [int(o) for o in np.unique(first) if o not in (0, 255)]:
            jobs.append(dict(video=video, object=obj, box=list(mask_box(first == obj)), frames=done))
            meta[(video, obj)] = (names, done, shown)
    with open(os.path.join(out, "jobs.json"), "w") as f:
        json.dump(jobs, f)

    # 2. Run the app's Swift tracker.
    exe = os.path.join(out, "fbdump")
    subprocess.run(["swiftc", "-O", os.path.join(HERE, "dump_masks", "main.swift"),
                    os.path.join(REPO, "iPhone-SAM-ViT", "FrameBankTracker.swift"),
                    os.path.join(REPO, "iPhone-SAM-ViT", "Signposts.swift"), "-o", exe], check=True)
    t0 = time.time()
    subprocess.run([exe, REPO, davis, os.path.join(out, "jobs.json"), out], check=True)
    os.remove(exe)

    # 3. Score.
    rows = []
    for video, obj in meta:
        names, done, shown = meta[(video, obj)]
        _, adir, _ = load_video(davis, video)
        bits = np.fromfile(os.path.join(out, f"{video}_{obj}.bin"), dtype=np.uint8)
        low = np.unpackbits(bits).reshape(len(done), 256, 256).astype(bool)
        slot = {f: k for k, f in enumerate(done)}
        js, fs = [], []
        for i, name in enumerate(names):
            ann = read_ann(adir, name)
            h, w = ann.shape
            s = shown[i]
            pred = (cv2.resize(low[slot[s]].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    if s >= 0 else np.zeros((h, w), bool))
            void = ann == 255
            js.append(j_score(pred, ann == obj, void))
            fs.append(f_score(pred, ann == obj, void))
        core = slice(1, len(js) - 1) if len(js) > 2 else slice(1, len(js))
        J, F = float(np.mean(js[core])), float(np.mean(fs[core]))
        rows.append(dict(video=video, object=obj, frames=len(names), processed=len(done), J=J, F=F, JF=(J + F) / 2,
                         fail=float(np.mean(np.array(js[core]) < 0.5))))
        os.remove(os.path.join(out, f"{video}_{obj}.bin"))

    with open(os.path.join(out, "per_object.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    timing = json.load(open(os.path.join(out, "timing.json")))
    med = {k: float(np.median([t[k] for t in timing])) for k in timing[0]}
    mean = lambda k: 100 * float(np.mean([r[k] for r in rows]))  # noqa: E731
    worst = sorted(rows, key=lambda r: r["JF"])[:5]
    md = [f"# DAVIS 2017 val: frame bank in the app ({args.tag})", "",
          f"{len(set(r['video'] for r in rows))} videos, {len(rows)} objects"
          + (f", real-time sim {args.fps:g} fps / {args.cost_ms:g} ms per processed frame" if args.fps else ", offline"),
          "", "| tracker | J&F | J | F | frames lost (IoU<0.5) |", "|---|---|---|---|---|",
          f"| frame bank (Core ML, Swift) | {(mean('J') + mean('F')) / 2:.1f} | {mean('J'):.1f} | {mean('F'):.1f} "
          f"| {mean('fail'):.1f}% |", "",
          "Worst objects: " + ", ".join(f"{r['video']}/{r['object']} {100 * r['JF']:.1f}" for r in worst), "",
          f"Mac ({len(timing)} tracked frames, median ms): " + ", ".join(f"{k} {v:.1f}" for k, v in med.items())
          + f"; total {sum(med.values()):.1f}. Wall time {time.time() - t0:.0f} s."]
    text = "\n".join(md)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
