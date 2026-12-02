"""Build the on-phone encoder accuracy check: test images, ground truth and PyTorch FP32 reference masks.

The app's Params tab has an "Encoder accuracy check" that runs every encoder / compute-unit combination on these
images through the app's own Segmenter (letterbox -> encoder -> SAMPromptDecoderFixed on the GPU, box prompt) and
reports, per combination:
  mIoU vs ground truth   mask IoU against the hand-drawn DAVIS outline (the "accuracy" axis of plot 1)
  agreement with FP32    mask IoU against PyTorch FP32's mask on the same input (pure numerical error)
  encoder p50 ms         on that chip

Test set: the first frame of each DAVIS 2017 val video (30 images, 61 objects), prompted with the box around each
object's outline. Images are stored already letterboxed to 512x512 exactly as Segmenter.encode does it, so the app's
letterbox is the identity and the phone sees the very pixels PyTorch saw. Scores are computed on the 256x256 low-res
mask, inside the unpadded image region.

Also runs the same check on this Mac with coremltools, as a sanity check for the phone numbers.

  ../efficientvit/.venv/bin/python encoder_check/make_encoder_check.py
Writes iPhone-SAM-ViT/EncoderCheck/ (bundled into the app) and encoder_check/mac_results.md.
After running the check on the phone, plot it with encoder_check/plot_encoder_check.py.
"""

import argparse
import base64
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "video_eval"))
from eval_davis import PAD_RGB, INPUT_SIDE, load_video, mask_box, read_ann, read_rgb, swift_round  # noqa: E402
from export_mask_decoder import MaskDecoderApp  # noqa: E402

MODELS = os.path.join(REPO, "iPhone-SAM-ViT", "Models")
# (label shown in the app, model file, compute unit) -- keep in sync with EncoderCheck.swift.
VARIANTS = [("Stock, GPU", "SAMImageEncoder", "gpu"), ("Stock, Neural Engine", "SAMImageEncoder", "ane"),
            ("Stock, all (Core ML picks)", "SAMImageEncoder", "all"), ("Stock, CPU", "SAMImageEncoder", "cpu"),
            ("ANE-safe, Neural Engine", "SAMImageEncoderANE", "ane"), ("ANE-safe, GPU", "SAMImageEncoderANE", "gpu")]


def letterbox(rgb):
    """Segmenter.encode's letterbox: long side 512, top-left, mean-colour pad. Returns canvas, (rows, cols) used."""
    h, w = rgb.shape[:2]
    scale = INPUT_SIDE / max(w, h)
    nw, nh = swift_round(w * scale), swift_round(h * scale)
    canvas = np.empty((INPUT_SIDE, INPUT_SIDE, 3), np.uint8)
    canvas[:] = PAD_RGB
    canvas[:nh, :nw] = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    return canvas, nh, nw


def to_canvas_mask(m, nh, nw):
    out = np.zeros((INPUT_SIDE, INPUT_SIDE), bool)
    out[:nh, :nw] = cv2.resize(m.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def pack(m256):
    return base64.b64encode(np.packbits(m256.astype(np.uint8).ravel()).tobytes()).decode()


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--davis", default=os.path.join(REPO, "..", "data", "DAVIS"))
    ap.add_argument("--efficientvit", default=os.path.join(REPO, "..", "efficientvit"))
    ap.add_argument("--skip_mac", action="store_true", help="don't run the Core ML variants on this Mac")
    args = ap.parse_args()
    davis = os.path.abspath(args.davis)
    out_dir = os.path.join(REPO, "iPhone-SAM-ViT", "EncoderCheck")
    os.makedirs(out_dir, exist_ok=True)

    # PyTorch FP32 reference: the released checkpoint, with the app's decoder wiring (all 4 masks, argmax IoU).
    cwd = os.getcwd()
    sys.path.insert(0, os.path.abspath(args.efficientvit))
    os.chdir(os.path.abspath(args.efficientvit))
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    sam = create_efficientvit_sam_model("efficientvit-sam-l0", pretrained=True).eval()
    os.chdir(cwd)
    dec = MaskDecoderApp(sam).eval()
    mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

    def decode_best(emb, box):
        x, y, w, h = box
        coords = torch.tensor([[[x, y], [x + w, y + h]]], dtype=torch.float32) * 2   # 512 canvas -> 1024 prompt
        masks, ious = dec(emb, coords, torch.tensor([[2.0, 3.0]]), torch.zeros(1, 1, 256, 256), torch.zeros(1))
        return masks[0, int(ious[0].argmax())].numpy() > 0

    videos = open(os.path.join(davis, "ImageSets", "2017", "val.txt")).read().split()
    items, canvases = [], []
    for k, video in enumerate(videos):
        fdir, adir, names = load_video(davis, video)
        canvas, nh, nw = letterbox(read_rgb(fdir, names[0]))
        ann = read_ann(adir, names[0])
        name = f"encoder_check_{k:02d}"
        # .pngdata, not .png: Xcode re-encodes .png files it copies into an iOS app ("PNG crush"); this keeps the
        # bytes exactly as written. The app decodes them with ImageIO, which ignores the extension.
        Image.fromarray(canvas).save(os.path.join(out_dir, name + ".pngdata"), format="PNG", optimize=True)
        x = (torch.from_numpy(canvas).permute(2, 0, 1)[None].float() - mean) / std
        with torch.no_grad():
            emb = sam.image_encoder(x)
        rows, cols = nh // 2, nw // 2                       # unpadded region of the 256x256 mask
        objects = []
        for obj in [int(o) for o in np.unique(ann) if o not in (0, 255)]:
            gt512 = to_canvas_mask(ann == obj, nh, nw)
            box = mask_box(gt512)
            gt256 = cv2.resize(gt512.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST).astype(bool)
            with torch.no_grad():
                ref = decode_best(emb, box)
            objects.append(dict(box=list(box), gt=pack(gt256), ref=pack(ref)))
        items.append(dict(image=name, video=video, rows=rows, cols=cols, objects=objects))
        canvases.append(canvas)
        print(f"[{k + 1}/{len(videos)}] {video}: {len(objects)} objects", flush=True)

    def unpack(s):
        return np.unpackbits(np.frombuffer(base64.b64decode(s), np.uint8)).reshape(256, 256).astype(bool)

    def score(masks_of):   # masks_of(item, obj_index) -> 256x256 bool; returns (mIoU vs GT, agreement vs FP32)
        g, r = [], []
        for it in items:
            v = (slice(0, it["rows"]), slice(0, it["cols"]))
            for j, o in enumerate(it["objects"]):
                m = masks_of(it, j)[v]
                g.append(iou(m, unpack(o["gt"])[v]))
                r.append(iou(m, unpack(o["ref"])[v]))
        return 100 * float(np.mean(g)), 100 * float(np.mean(r))

    fp32_miou, _ = score(lambda it, j: unpack(it["objects"][j]["ref"]))
    n_obj = sum(len(it["objects"]) for it in items)
    manifest = dict(note="Generated by encoder_check/make_encoder_check.py", objects=n_obj,
                    reference=dict(label="PyTorch FP32 (Mac)", miou=fp32_miou), items=items)
    with open(os.path.join(out_dir, "encoder_check.json"), "w") as f:
        json.dump(manifest, f)
    print(f"PyTorch FP32: mIoU {fp32_miou:.2f} on {n_obj} objects")

    if args.skip_mac:
        return
    import coremltools as ct
    units = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "ane": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY,
             "all": ct.ComputeUnit.ALL}
    decoder = ct.models.MLModel(os.path.join(MODELS, "SAMPromptDecoderFixed.mlpackage"),
                                compute_units=ct.ComputeUnit.CPU_AND_GPU)
    lines = ["# Encoder accuracy check on this Mac (coremltools)", "",
             f"{len(items)} DAVIS val first frames, {n_obj} objects, box prompts, decoder `SAMPromptDecoderFixed` on GPU.",
             "", "| Encoder, chip | mIoU vs ground truth | agreement with FP32 | encoder p50 ms |", "|---|---|---|---|",
             f"| PyTorch FP32 | {fp32_miou:.1f} | 100.0 | |"]
    for label, model, unit in VARIANTS:
        enc = ct.models.MLModel(os.path.join(MODELS, model + ".mlpackage"), compute_units=units[unit])
        enc.predict({"image": Image.fromarray(canvases[0])})      # warm up (first ANE call compiles)
        masks, ms = {}, []
        for it, canvas in zip(items, canvases):
            t = time.perf_counter()
            emb = enc.predict({"image": Image.fromarray(canvas)})["image_embeddings"]
            ms.append((time.perf_counter() - t) * 1000)
            for j, o in enumerate(it["objects"]):
                x, y, w, h = o["box"]
                coords = np.array([[[x, y], [x + w, y + h]]], np.float32) * 2
                out = decoder.predict({"image_embeddings": emb.astype(np.float16),
                                       "point_coords": coords.astype(np.float16),
                                       "point_labels": np.array([[2, 3]], np.float16)})
                m = np.asarray(out["masks"], np.float32)[0]
                masks[(it["image"], j)] = m[int(np.argmax(out["iou_predictions"]))] > 0
        g, r = score(lambda it, j: masks[(it["image"], j)])
        lines.append(f"| {label} | {g:.1f} | {r:.1f} | {np.median(ms):.1f} |")
        print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    open(os.path.join(HERE, "mac_results.md"), "w").write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
