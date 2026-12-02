"""Track objects through a video with the frame-bank model (EfficientViT-SAM-L0 + adapters + EdgeTAM memory).

Give it a video (folder of JPEG frames, or an .mp4) and a first-frame prompt: one or more boxes, or a mask PNG.
Writes one mask PNG per frame (pixel value = object id) and an overlay video. Runs on CUDA, Apple MPS, or CPU.

  python track_video.py --video clip.mp4 --box 100,80,300,400 --out out/clip
  python track_video.py --video frames_dir/ --mask0 first_frame_mask.png --out out/clip --mem_int8
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_eval  # noqa: E402

PALETTE = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212]], np.uint8)


def to_frames(video, tmp):
    """EdgeTAM's loader wants a folder of numbered JPEGs; extract them from an .mp4 if needed."""
    if os.path.isdir(video):
        return video
    import av

    with av.open(video) as c:
        for i, f in enumerate(c.decode(video=0)):
            f.to_image().save(os.path.join(tmp, f"{i:05d}.jpg"), quality=95)
    return tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="folder of JPEG frames, or a video file")
    ap.add_argument("--box", action="append", default=[], help="x0,y0,x1,y1 in frame-0 pixels; repeat for more objects")
    ap.add_argument("--mask0", help="frame-0 mask PNG, pixel value = object id (0 = background)")
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "stage_a_adapters.pt"))
    ap.add_argument("--mem_int8", action="store_true", help="store the memory bank as int8 (our shipped setting)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.box and not args.mask0:
        ap.error("give --box (one per object) or --mask0")

    dev = torch.device(args.device)
    final_eval.MEM.update(int8=args.mem_int8)
    pred = final_eval.build("l0", args.weights, True, dev)
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    try:
        frames_dir = to_frames(args.video, tmp)
        names = sorted(os.path.splitext(p)[0] for p in os.listdir(frames_dir) if p.lower().endswith((".jpg", ".jpeg")))
        cast = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
        with torch.inference_mode(), cast:
            st = pred.init_state(video_path=frames_dir)
            if args.mask0:
                m0 = np.array(Image.open(args.mask0))
                for k in [int(k) for k in np.unique(m0) if k != 0]:
                    pred.add_new_mask(st, 0, k, m0 == k)
            for k, b in enumerate(args.box, start=1):
                pred.add_new_points_or_box(st, 0, k, box=np.array([float(v) for v in b.split(",")], np.float32))
            t, segs = time.perf_counter(), {}
            for fi, oids, lo in pred.propagate_in_video(st):
                ann = np.zeros(lo.shape[-2:], np.uint8)
                for i, o in enumerate(oids):
                    ann[(lo[i, 0] > 0).cpu().numpy()] = o
                segs[fi] = ann
            dt = time.perf_counter() - t
        for fi, ann in segs.items():
            im = Image.fromarray(ann, "P")
            im.putpalette(PALETTE.flatten().tolist())
            im.save(os.path.join(args.out, "masks", f"{names[fi]}.png"))
            img = np.array(Image.open(os.path.join(frames_dir, names[fi] + ".jpg")).convert("RGB")).astype(np.float32)
            on = ann > 0
            img[on] = 0.45 * img[on] + 0.55 * PALETTE[ann[on] % len(PALETTE)]
            Image.fromarray(img.astype(np.uint8)).save(os.path.join(tmp, f"ov_{fi:05d}.png"))
        print(f"{len(segs)} frames in {dt:.1f}s ({len(segs) / dt:.1f} FPS on {args.device}) -> {args.out}/masks/")
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(tmp, "ov_%05d.png"),
                            "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", os.path.join(args.out, "overlay.mp4")],
                           check=True)
            print(f"overlay video -> {args.out}/overlay.mp4")
        else:
            print("ffmpeg not found: skipped overlay.mp4 (masks are saved)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
