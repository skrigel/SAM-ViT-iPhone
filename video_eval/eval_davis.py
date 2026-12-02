"""Video tracking accuracy of the iPhone app's pipeline on DAVIS 2017 (semi-supervised, box-initialised).

What it measures: the app's *whole loop*, not the model alone. For each object in each video it
  1. takes the box around the object's first-frame ground-truth mask (stands in for the user's drawn box),
  2. runs the same pipeline as the app on every frame: letterbox -> encoder (or reuse the cached embedding,
     per the stride) -> fixed decoder with the box as two corners (labels 2, 3) -> mask -> tracking update,
  3. scores the mask the app would show against the hand-labelled mask.

The tracking rules are a line-by-line port of iPhone-SAM-ViT/FrameWorker.swift and Segmenter.swift:
  tracker "old":     vary-encoding as committed (box from every positive pixel, size checks vs the previous box
                     only, box updated on every frame)
  tracker "guarded": four extra guards that were tried and reverted (box from the largest blob, size limits vs
                     the drawn box, centre-jump check, box updated only on encoded frames)
  features are added with "+name", e.g. "old+motion+reid" is what the app runs now (see FEATURES below).
Keep this in sync with the Swift code if either changes. Results of every run: video_eval/EXPERIMENTS.md.

Scores (DAVIS conventions: first and last frame excluded, mean per object, then mean over objects):
  J    region similarity = mask IoU
  F    boundary F-measure (DAVIS tolerance: 0.008 x image diagonal)
  J&F  their mean, the headline number
  fail % of frames with IoU < 0.5 (track effectively lost)

Optional real-time simulation (--fps/--enc_ms/--dec_ms): frames that arrive while the previous one is still
being processed are dropped, as AVFoundation does, and every frame is scored against the most recent mask the
app had finished, which is what the user sees on screen. Use latencies measured on the iPhone.

Usage (from SAM-ViT-iPhone/, with efficientvit/.venv which has coremltools + opencv):
  PY=../efficientvit/.venv/bin/python
  $PY video_eval/eval_davis.py --davis ../data/DAVIS --tag quick --videos bike-packing,dog --max_frames 30
  $PY video_eval/eval_davis.py --davis ../data/DAVIS --tag baseline \
      --trackers old,guarded --strides 1,2,4 --select argmax
Results go to video_eval/results/<tag>/: summary.md, summary.json, per_object.csv, per_frame.json.
"""

import argparse
import csv
import json
import os
import time

import coremltools as ct
import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
APP_MODELS = os.path.join(os.path.dirname(HERE), "iPhone-SAM-ViT", "Models")

INPUT_SIDE = 512          # Segmenter.inputSide
PROMPT_SIDE = 1024.0      # Segmenter.promptSide
PAD_RGB = (124, 116, 104)
UNITS = {"cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU,
         "ane": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL}


def swift_round(x):
    """Swift's .rounded() rounds half away from zero; Python's round() rounds half to even."""
    return int(np.floor(x + 0.5))


# ----------------------------------------------------------------------------------------------- models

class Pipeline:
    """Encoder + decoder exactly as Segmenter.swift calls them."""

    def __init__(self, encoder, decoder, encoder_unit, decoder_unit):
        self.encoder = ct.models.MLModel(encoder, compute_units=UNITS[encoder_unit])
        self.decoder = ct.models.MLModel(decoder, compute_units=UNITS[decoder_unit])
        spec = self.decoder.get_spec()
        fp16 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT16
        types = {d.name: d.type.multiArrayType.dataType for d in spec.description.input}
        # Match whatever the decoder declares, like Segmenter.decode does.
        self.prompt_dtype = np.float16 if types.get("point_coords") == fp16 else np.float32
        self.emb_dtype = np.float16 if types.get("image_embeddings") == fp16 else np.float32
        self.has_mask_input = "mask_input" in types
        self.encode_ms, self.decode_ms = [], []

    def encode(self, rgb):
        """Letterbox (long side 512, top-left, mean-colour pad) and run the encoder. Returns (embedding, promptScale)."""
        h, w = rgb.shape[:2]
        scale = INPUT_SIDE / max(w, h)
        nw, nh = swift_round(w * scale), swift_round(h * scale)
        small = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
        canvas = np.empty((INPUT_SIDE, INPUT_SIDE, 3), np.uint8)
        canvas[:] = PAD_RGB
        canvas[:nh, :nw] = small
        t = time.perf_counter()
        emb = self.encoder.predict({"image": Image.fromarray(canvas)})["image_embeddings"]
        self.encode_ms.append((time.perf_counter() - t) * 1000)
        return np.asarray(emb, self.emb_dtype), PROMPT_SIDE / max(w, h)

    def decode(self, emb, box, prompt_scale, mask_hint=None):
        """box = (x, y, w, h) in frame pixels. Returns (masks [4,256,256] float32 logits, ious [4])."""
        x, y, bw, bh = box
        coords = np.array([[[x, y], [x + bw, y + bh]]], np.float32) * prompt_scale
        labels = np.array([[2, 3]], np.float32)
        feed = {"image_embeddings": emb, "point_coords": coords.astype(self.prompt_dtype),
                "point_labels": labels.astype(self.prompt_dtype)}
        if self.has_mask_input:
            has = mask_hint is not None
            feed["mask_input"] = (mask_hint if has else np.zeros((256, 256)))[None, None].astype(self.prompt_dtype)
            feed["has_mask_input"] = np.array([1.0 if has else 0.0], self.prompt_dtype)
        t = time.perf_counter()
        out = self.decoder.predict(feed)
        self.decode_ms.append((time.perf_counter() - t) * 1000)
        return (np.asarray(out["masks"], np.float32)[0], np.asarray(out["iou_predictions"], np.float32)[0])


# ----------------------------------------------------------------------------------------------- app logic

SPECK_FRAC = 0.1   # "specks" guard: ignore fragments smaller than this fraction of the largest one


def render(masks, index, frame_w, frame_h, prompt_scale, largest_blob, speck_frac=0.0):
    """Port of Segmenter.render: crop the low-res logits to the unpadded region, threshold at 0,
    and return (low-res boolean mask, box in frame pixels as (x, y, w, h) or None if empty)."""
    mask_side = masks.shape[-1]
    mask_per_prompt = mask_side / PROMPT_SIDE
    width = max(1, min(mask_side, swift_round(frame_w * prompt_scale * mask_per_prompt)))
    height = max(1, min(mask_side, swift_round(frame_h * prompt_scale * mask_per_prompt)))
    pos = masks[index, :height, :width] > 0

    sel = pos
    if (largest_blob or speck_frac > 0) and pos.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(pos.astype(np.uint8), connectivity=4)
        areas = stats[1:, cv2.CC_STAT_AREA]
        if largest_blob:
            sel = labels == 1 + int(np.argmax(areas))
        else:
            keep = 1 + np.nonzero(areas >= speck_frac * areas.max())[0]
            sel = np.isin(labels, keep)
    ys, xs = np.nonzero(sel)
    if len(xs) == 0:
        return pos, None
    f = 1 / (mask_per_prompt * prompt_scale)
    box = (xs.min() * f, ys.min() * f, (xs.max() - xs.min() + 1) * f, (ys.max() - ys.min() + 1) * f)
    return pos, box


def upsample(lowres, frame_w, frame_h):
    """What the app draws: the low-res mask stretched over the frame without interpolation."""
    return cv2.resize(lowres.astype(np.uint8), (frame_w, frame_h), interpolation=cv2.INTER_NEAREST).astype(bool)


def area(b):
    return b[2] * b[3]


def center(b):
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def expand_and_clip(b, margin, frame_w, frame_h):
    """CGRect.insetBy(dx: -m*w, dy: -m*h).intersection(frame)."""
    x, y, w, h = b
    x0, y0 = x - margin * w, y - margin * h
    x1, y1 = x + w + margin * w, y + h + margin * h
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, frame_w), min(y1, frame_h)
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


FEATURES = ("blob", "anchor", "jump", "enconly", "specks", "motion", "cam", "embshift", "maskhint", "reid")
# "blob", "anchor", "jump", "enconly" = the four guards in "guarded" (all hurt);
# "specks" = drop only tiny fragments (hurt); "motion" = shift the box by its recent velocity;
# "cam" = also shift it by the camera's own motion (and measure velocity relative to the scene);
# "embshift" = on skipped frames, shift the cached embedding by the camera motion instead of reusing it as is;
# "maskhint" = pass the previous mask to SAM as a hint (needs a decoder with mask_input, see export_mask_decoder.py);
# "reid" = remember the object's appearance (embedding fingerprint), reject masks that don't match it,
#          and search the whole image for it after REID_LOST_AFTER failures in a row


def parse_tracker(name):
    """'old' = no guards, 'guarded' = the four original guards. Toggle single guards with suffixes:
    'guarded-noanchor-nojump' drops two, 'old+blob' adds one."""
    parts = name.replace("+", " +").replace("-", " -").split()
    base, mods = parts[0], parts[1:]
    assert base in ("old", "guarded"), name
    on = {"blob", "anchor", "jump", "enconly"} if base == "guarded" else set()
    for m in mods:
        feat = m[3:] if m.startswith("-no") else m[1:]
        assert feat in FEATURES, f"unknown guard {feat!r} in {name!r}; choose from {FEATURES}"
        (on.discard if m.startswith("-") else on.add)(feat)
    return on


class Tracker:
    """Port of FrameWorker.process's tracking update, with each guard switchable."""

    def __init__(self, kind, drawn, frame_w, frame_h, min_iou=0.5, box_margin=0.02, max_area_change=1.25,
                 max_frame_coverage=0.6, min_area_vs_drawn=0.25, max_area_vs_drawn=2.0, max_center_jump=0.5,
                 v_smooth=0.5, v_decay=0.7, cam=None):
        self.on = parse_tracker(kind)
        self.cam = cam   # cumulative camera translation per frame index, (n, 2) frame pixels
        self.prompt, self.drawn = drawn, drawn
        self.fw, self.fh = frame_w, frame_h
        self.min_iou, self.margin, self.max_change = min_iou, box_margin, max_area_change
        self.max_cov, self.min_vs, self.max_vs, self.max_jump = (max_frame_coverage, min_area_vs_drawn,
                                                                 max_area_vs_drawn, max_center_jump)
        self.force_encode = True
        # Motion prediction. Boxes are tagged with the frame index of the image they were measured on
        # (with a reused embedding that's the last encoded frame, not the current one).
        self.prompt_t = 0
        self.v = np.zeros(2)                 # box-centre velocity, frame pixels per frame
        self.last_c, self.last_t = center(drawn), 0
        self.v_smooth, self.v_decay = v_smooth, v_decay

    def prompt_for(self, image_t):
        """The box to send for an image taken at frame `image_t`: the tracked box, moved along the
        velocity for the frames since it was measured (when motion prediction is on)."""
        if not ({"motion", "cam"} & self.on) or image_t <= self.prompt_t:
            return self.prompt
        d = np.zeros(2)
        if "motion" in self.on:
            d += self.v * (image_t - self.prompt_t)
        if "cam" in self.on:
            d += self.cam[image_t] - self.cam[self.prompt_t]
        dx, dy = d
        x, y, w, h = self.prompt
        x = min(max(x + dx, -w / 2), self.fw - w / 2)    # keep at least half the box on screen
        y = min(max(y + dy, -h / 2), self.fh - h / 2)
        return expand_and_clip((x, y, w, h), 0.0, self.fw, self.fh)

    @property
    def largest_blob(self):
        return "blob" in self.on

    @property
    def speck_frac(self):
        return SPECK_FRAC if "specks" in self.on else 0.0

    def update(self, box, iou, encoded, image_t=0, sent=None, appearance_ok=True):
        """Decide whether the new mask box is believable and, if so, make it (plus the margin) the next prompt.
        `sent` is the box actually given to SAM (after motion prediction); size checks compare against it.
        `appearance_ok` is False when re-identification rejected the mask. Returns whether it was plausible."""
        cur = sent if sent is not None else self.prompt
        if box is None or box[2] <= 0 or box[3] <= 0 or not appearance_ok:
            plausible = False
        else:
            old_a, new_a = max(area(cur), 1), area(box)
            plausible = (iou >= self.min_iou
                         and new_a <= old_a * self.max_change and new_a >= old_a / self.max_change
                         and new_a <= self.fw * self.fh * self.max_cov)
            if "anchor" in self.on:
                drawn_a = max(area(self.drawn), 1)
                plausible = plausible and drawn_a * self.min_vs <= new_a <= drawn_a * self.max_vs
            if "jump" in self.on:
                jump = np.hypot(box[0] + box[2] / 2 - (cur[0] + cur[2] / 2), box[1] + box[3] / 2 - (cur[1] + cur[3] / 2))
                plausible = plausible and jump <= np.hypot(cur[2], cur[3]) * self.max_jump
        follow = plausible and (encoded or "enconly" not in self.on)
        if follow:
            self.prompt = expand_and_clip(box, self.margin, self.fw, self.fh)
            self.prompt_t = image_t
            if image_t > self.last_t:   # a new image: update the velocity estimate
                c = center(box)
                moved = c - self.last_c
                if "cam" in self.on:            # object motion relative to the scene
                    moved = moved - (self.cam[image_t] - self.cam[self.last_t])
                inst = moved / (image_t - self.last_t)
                self.v = self.v_smooth * inst + (1 - self.v_smooth) * self.v
                self.last_c, self.last_t = c, image_t
        elif not plausible:
            self.v = self.v * self.v_decay       # lost: stop extrapolating as confidently
            if "enconly" in self.on:
                self.force_encode = True
        return plausible


# ----------------------------------------------------------------------------------------------- DAVIS

def load_video(davis, video):
    fdir = os.path.join(davis, "JPEGImages", "480p", video)
    adir = os.path.join(davis, "Annotations", "480p", video)
    names = sorted(os.path.splitext(n)[0] for n in os.listdir(fdir) if n.endswith(".jpg"))
    return fdir, adir, names


def read_rgb(fdir, name):
    return np.asarray(Image.open(os.path.join(fdir, name + ".jpg")).convert("RGB"))


def read_ann(adir, name):
    return np.asarray(Image.open(os.path.join(adir, name + ".png")))   # palette indices: 0 bg, k object, 255 void


def mask_box(m):
    ys, xs = np.nonzero(m)
    return (float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))


def j_score(pred, gt, void):
    pred, gt = pred & ~void, gt & ~void
    union = (pred | gt).sum()
    return 1.0 if union == 0 else float((pred & gt).sum() / union)


def seg2bmap(seg):
    """DAVIS boundary map (same-size case of the official seg2bmap)."""
    seg = seg.astype(bool)
    e = np.zeros_like(seg); s = np.zeros_like(seg); se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]; s[:-1, :] = seg[1:, :]; se[:-1, :-1] = seg[1:, 1:]
    b = (seg ^ e) | (seg ^ s) | (seg ^ se)
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = False
    return b


def f_score(pred, gt, void, bound_th=0.008):
    pred, gt = pred & ~void, gt & ~void
    r = int(np.ceil(bound_th * np.linalg.norm(pred.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    pb, gb = seg2bmap(pred), seg2bmap(gt)
    pd = cv2.dilate(pb.astype(np.uint8), kernel).astype(bool)
    gd = cv2.dilate(gb.astype(np.uint8), kernel).astype(bool)
    n_p, n_g = pb.sum(), gb.sum()
    if n_p == 0 and n_g == 0:
        return 1.0
    if n_p == 0 or n_g == 0:
        return 0.0
    precision = (pb & gd).sum() / n_p
    recall = (gb & pd).sum() / n_g
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


# ----------------------------------------------------------------------------------------------- camera motion

def camera_offsets(frames_rgb):
    """Cumulative global translation of the image content from frame 0, in frame pixels, via phase
    correlation on half-resolution grayscale (the Python stand-in for the app's Vision registration)."""
    gray = [cv2.cvtColor(cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames_rgb]
    win = cv2.createHanningWindow(gray[0].shape[::-1], cv2.CV_32F)
    cum = [np.zeros(2)]
    for a, b in zip(gray, gray[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
        cum.append(cum[-1] + 2 * np.array([dx, dy]))
    return np.array(cum)


def shift_logits(logits, d_frame, prompt_scale, fill=-20.0):
    """Translate a 256x256 low-res mask (covering the padded 1024 frame) by d_frame frame pixels."""
    n = logits.shape[-1]
    cell = PROMPT_SIDE / n / prompt_scale
    sx, sy = int(round(d_frame[0] / cell)), int(round(d_frame[1] / cell))
    if sx == 0 and sy == 0:
        return logits
    out = np.full_like(logits, fill)
    ys, yd = (slice(0, n - sy), slice(sy, n)) if sy >= 0 else (slice(-sy, n), slice(0, n + sy))
    xs, xd = (slice(0, n - sx), slice(sx, n)) if sx >= 0 else (slice(-sx, n), slice(0, n + sx))
    out[yd, xd] = logits[ys, xs]
    return out


def shift_embedding(emb, d_frame, prompt_scale):
    """Translate a (1, C, 64, 64) embedding by d_frame (frame pixels), rounded to whole cells; edges replicate."""
    cell = PROMPT_SIDE / emb.shape[-1] / prompt_scale          # frame pixels per embedding cell
    sx, sy = int(round(d_frame[0] / cell)), int(round(d_frame[1] / cell))
    if sx == 0 and sy == 0:
        return emb
    n = emb.shape[-1]
    ix = np.clip(np.arange(n) - sx, 0, n - 1)
    iy = np.clip(np.arange(n) - sy, 0, n - 1)
    return emb[:, :, iy][:, :, :, ix]


# ----------------------------------------------------------------------------------------------- appearance

REID_LOST_AFTER = 3      # failed frames in a row before searching the whole image
REID_EMA = 0.1           # how fast the remembered appearance adapts to accepted masks


# ------------------------------------------------------------------------------------- adaptive stride
# Port of iPhone-SAM-ViT/StridePolicy.swift (EncodeClock, StrideController) and MotionDetector.swift
# (BoxMotionDetector). Stride "a1-4" = StrideSpec.adaptive(fastest: 1, slowest: 4): the target encode rate roams
# between camera/4 and camera/1 Hz. Time is frame index / --camera_hz (DAVIS is 24 fps).

def parse_stride(s):
    """'4' -> 4 (fixed, every 4th frame); 'a1-4' -> (1, 4) (adaptive between stride 1 and stride 4)."""
    if s.startswith("a"):
        fast, slow = (int(x) for x in s[1:].split("-"))
        return (fast, slow)
    return int(s)


def stride_label(stride):
    return f"a{stride[0]}-{stride[1]}" if isinstance(stride, tuple) else str(stride)


class EncodeClock:
    """EncodeClock: deadline-based, so the target rate can be any real number, not just 1/N."""

    def __init__(self, camera_hz, target_hz):
        self.camera_hz, self.target_hz, self.scheduled = camera_hz, target_hz, 0.0

    def should_encode(self, now, force):
        period = 1 / max(self.target_hz, 0.1)
        if force:
            self.scheduled = now + period
            return True
        if now < self.scheduled - 0.4 / max(self.camera_hz, 1):   # jitter tolerance
            return False
        self.scheduled += period                                   # stay phase-locked to the grid
        if self.scheduled <= now:                                  # resync after a stall
            self.scheduled = now + period
        return True


def stride_controller(hz, lo, hi, iou, motion, plausible, iou_floor=0.6, motion_floor=0.03,
                      speed_up=1.35, slow_down=0.97):
    """StrideController.next: lost -> fastest; low IoU or fast motion -> x1.35; otherwise x0.97."""
    if lo >= hi:
        return lo
    if not plausible:
        proposed = hi
    elif (iou is not None and iou < iou_floor) or (motion is not None and motion > motion_floor):
        proposed = hz * speed_up
    elif iou is None and motion is None:
        proposed = hz
    else:
        proposed = hz * slow_down
    return min(max(proposed, lo), hi)


class BoxMotion:
    """BoxMotionDetector: box-centre displacement per frame / box diagonal, low-passed (smoothing 0.5, gain 1)."""

    def __init__(self, smoothing=0.5, gain=1.0):
        self.smoothing, self.gain, self.last, self.value = smoothing, gain, None, None

    def observe(self, box):
        empty = box is None or box[2] <= 0 or box[3] <= 0
        if not empty and self.last is not None:
            dx, dy = center(box) - center(self.last)
            diag = float(np.hypot(self.last[2], self.last[3]))
            if diag > 0:
                raw = float(np.hypot(dx, dy)) / diag * self.gain
                f = min(max(self.smoothing, 0), 0.99)
                self.value = raw if self.value is None else self.value * f + raw * (1 - f)
        self.last = None if empty else box


def fingerprint(emb, logits):
    """Mean embedding vector (unit length) over the cells the mask covers, or None if it covers none."""
    n = emb.shape[-1]
    cover = (logits > 0).reshape(n, logits.shape[0] // n, n, logits.shape[1] // n).mean(axis=(1, 3)) > 0.5
    if not cover.any():
        return None
    f = emb[0][:, cover].astype(np.float32).mean(axis=1)
    return f / (np.linalg.norm(f) + 1e-6)


def search_box(emb, ref, size, frame_w, frame_h, prompt_scale):
    """Box of `size` (w, h) centred on the embedding cell most similar to `ref`, inside the real image."""
    n = emb.shape[-1]
    e = emb[0].astype(np.float32).reshape(emb.shape[1], -1)
    sim = (ref @ e) / (np.linalg.norm(e, axis=0) + 1e-6)
    sim = sim.reshape(n, n)
    cell = PROMPT_SIDE / n / prompt_scale
    sim[int(np.ceil(frame_h / cell)):, :] = -np.inf     # padding below the image
    sim[:, int(np.ceil(frame_w / cell)):] = -np.inf     # padding to the right
    cy, cx = np.unravel_index(int(np.argmax(sim)), sim.shape)
    x, y = (cx + 0.5) * cell - size[0] / 2, (cy + 0.5) * cell - size[1] / 2
    return expand_and_clip((x, y, size[0], size[1]), 0.0, frame_w, frame_h)


# ----------------------------------------------------------------------------------------------- run

def track_object(frames_rgb, gts, voids, obj, cfg, pipe, emb_cache, args, cam=None):
    """Run one config on one object. Returns per-frame (J, F) lists over all frames (frame 0 = given) and the
    number of encoder runs."""
    h, w = gts[0].shape
    first = gts[0] == obj
    tracker = Tracker(cfg["tracker"], mask_box(first), w, h, box_margin=cfg["margin"],
                      v_smooth=cfg["v_smooth"], v_decay=cfg["v_decay"], cam=cam)
    embshift = "embshift" in tracker.on
    maskhint = "maskhint" in tracker.on
    if maskhint:
        assert pipe.has_mask_input, "maskhint needs --decoder with mask_input (export_mask_decoder.py)"
    hint = None                               # previous chosen mask logits (256x256), None = no hint
    reid = "reid" in tracker.on
    ref, fails = None, 0                      # remembered appearance; failed frames in a row
    stride = cfg["stride"]
    adaptive = isinstance(stride, tuple)
    if adaptive:                              # FrameWorker: controller + clock + box motion
        cam_hz = args.camera_hz
        lo, hi = cam_hz / max(stride), cam_hz / min(stride)
        clock, motion_src = EncodeClock(cam_hz, cam_hz / stride[0]), BoxMotion()
    encodes = 0
    realtime = args.fps > 0
    period = 1.0 / args.fps if realtime else 0.0

    emb, prompt_scale, since_encode, emb_t = None, None, 0, 0
    busy_until, shown = -1.0, None            # realtime: when the pipeline frees up, mask on screen
    pending = []                              # realtime: (ready_time, mask) not yet on screen
    js, fs = [], []
    for i in range(len(gts)):
        t = i * period
        if realtime:
            while pending and pending[0][0] <= t:
                shown = pending.pop(0)[1]
        process = (not realtime) or t >= busy_until
        if process:
            if adaptive:
                now = i / args.camera_hz
                # Before the gate: last frame's box motion (a reactive source) may raise the rate.
                clock.target_hz = stride_controller(clock.target_hz, lo, hi, None, motion_src.value, True)
                encode = clock.should_encode(now, force=emb is None or tracker.force_encode)
            else:
                encode = emb is None or tracker.force_encode or since_encode + 1 >= stride
            encodes += encode
            if encode:
                if i not in emb_cache:
                    emb_cache[i] = pipe.encode(frames_rgb[i])
                emb, prompt_scale = emb_cache[i]
                tracker.force_encode, since_encode, emb_t = False, 0, i
            else:
                since_encode += 1
            emb_use, image_t = emb, emb_t
            if embshift and not encode:     # approximate this frame's embedding from the cached one
                emb_use, image_t = shift_embedding(emb, cam[i] - cam[emb_t], prompt_scale), i
            sent = tracker.prompt_for(image_t)
            use_hint = None
            if maskhint and hint is not None:   # move the hint along with the box
                d = center(sent) - center(tracker.prompt)
                use_hint = shift_logits(hint, d, prompt_scale)
            masks, ious = pipe.decode(emb_use, sent, prompt_scale, use_hint)
            idx = 0 if cfg["select"] == "mask0" else int(np.argmax(ious))
            lowres, box = render(masks, idx, w, h, prompt_scale, tracker.largest_blob, tracker.speck_frac)
            app_ok = True
            if reid:
                f = fingerprint(emb_use, masks[idx])
                if ref is None:                   # first frame: the drawn box defines the object
                    ref = f
                elif f is None or float(f @ ref) < cfg["reid_tau"]:
                    app_ok = False
                    if fails + 1 >= REID_LOST_AFTER:
                        # Lost for a while: look for the object everywhere, at its last known size.
                        cand = search_box(emb_use, ref, tracker.prompt[2:], w, h, prompt_scale)
                        m2, i2 = pipe.decode(emb_use, cand, prompt_scale)
                        k2 = 0 if cfg["select"] == "mask0" else int(np.argmax(i2))
                        f2 = fingerprint(emb_use, m2[k2])
                        if f2 is not None and float(f2 @ ref) >= cfg["reid_tau"]:
                            masks, ious, idx, sent = m2, i2, k2, cand
                            lowres, box = render(masks, idx, w, h, prompt_scale, tracker.largest_blob,
                                                 tracker.speck_frac)
                            tracker.prompt, tracker.prompt_t, tracker.v = cand, image_t, np.zeros(2)
                            tracker.last_c, tracker.last_t = center(cand), image_t   # motion starts afresh
                            f, app_ok = f2, True
            ok = tracker.update(box, float(ious[idx]), encode or embshift, image_t, sent, app_ok)
            if adaptive:                    # after decode: box motion and the predicted IoU feed the controller
                motion_src.observe(box)
                clock.target_hz = stride_controller(clock.target_hz, lo, hi, float(ious[idx]), None, ok)
            if reid:
                fails = 0 if ok else fails + 1
                if ok and f is not None:
                    ref = (1 - REID_EMA) * ref + REID_EMA * f
                    ref /= np.linalg.norm(ref) + 1e-6
            hint = masks[idx] if ok else None         # never feed a mask we didn't trust
            pred = upsample(lowres, w, h)
            if realtime:
                cost = ((args.enc_ms if encode else 0.0) + args.dec_ms) / 1000
                busy_until = t + cost
                pending.append((t + cost, pred))
                while pending and pending[0][0] <= t:      # zero-latency case: visible immediately
                    shown = pending.pop(0)[1]
            else:
                shown = pred
        disp = shown if shown is not None else np.zeros((h, w), bool)
        gt = gts[i] == obj
        js.append(j_score(disp, gt, voids[i]))
        fs.append(f_score(disp, gt, voids[i]))
    return js, fs, encodes


def main():
    """Parse the options, run every (tracker, stride, mask rule, margin, ...) config on every object, write results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--davis", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", "DAVIS"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--videos", default="", help="comma-separated subset (default: whole split)")
    ap.add_argument("--max_frames", type=int, default=0, help="truncate each video (quick tests)")
    # Default: the app's live encoder since Dec 2, Em's ANE-safe export on the Neural Engine (the stock
    # SAMImageEncoder is numerically off in FP16 on the iPhone: 63.5 mIoU on its GPU, 14 on its ANE; encoder_check/).
    ap.add_argument("--encoder", default=os.path.join(APP_MODELS, "SAMImageEncoderANE.mlpackage"))
    ap.add_argument("--decoder", default=os.path.join(APP_MODELS, "SAMPromptDecoderFixed.mlpackage"))
    ap.add_argument("--encoder_unit", default="ane", choices=UNITS)
    ap.add_argument("--decoder_unit", default="gpu", choices=UNITS)
    ap.add_argument("--trackers", default="old,guarded")
    ap.add_argument("--strides", default="1,2,4", help="fixed N = every Nth frame; aF-S = adaptive (app), e.g. a1-4")
    ap.add_argument("--camera_hz", type=float, default=24, help="adaptive stride: frame rate the clock runs on")
    ap.add_argument("--margins", default="0.02", help="box growth per update, e.g. 0.02,0.05,0.1 (app: 0.02)")
    ap.add_argument("--v_smooths", default="0.5", help="motion: weight of the newest velocity sample")
    ap.add_argument("--v_decays", default="0.7", help="motion: velocity multiplier after a failed update")
    ap.add_argument("--reid_taus", default="0.7", help="reid: minimum appearance similarity (cosine)")
    ap.add_argument("--select", default="argmax", help="argmax (app default), mask0, or both: argmax,mask0")
    ap.add_argument("--fps", type=float, default=0, help="real-time simulation frame rate (0 = off, DAVIS is 24)")
    ap.add_argument("--enc_ms", type=float, default=0, help="real-time sim: encoder latency on the phone")
    ap.add_argument("--dec_ms", type=float, default=0, help="real-time sim: decoder + mask latency on the phone")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    if args.videos:
        videos = args.videos.split(",")
    else:
        with open(os.path.join(args.davis, "ImageSets", "2017", args.split + ".txt")) as fh:
            videos = [v.strip() for v in fh if v.strip()]
    configs = [dict(tracker=t, stride=parse_stride(s), select=sel, margin=float(m), v_smooth=float(vs), v_decay=float(vd))
               for t in args.trackers.split(",") for s in args.strides.split(",") for sel in args.select.split(",")
               for m in args.margins.split(",") for vs in args.v_smooths.split(",") for vd in args.v_decays.split(",")]
    taus = [float(t) for t in args.reid_taus.split(",")]
    configs = [dict(c, reid_tau=t) for c in configs
               for t in (taus if "reid" in parse_tracker(c["tracker"]) else taus[:1])]

    def cfg_name(c):
        n = f"{c['tracker']}/s{stride_label(c['stride'])}/{c['select']}/m{c['margin']:g}"
        if (c["v_smooth"], c["v_decay"]) != (0.5, 0.7):
            n += f"/vs{c['v_smooth']:g}/vd{c['v_decay']:g}"
        if "reid" in parse_tracker(c["tracker"]):
            n += f"/tau{c['reid_tau']:g}"
        return n
    names = {id(c): cfg_name(c) for c in configs}
    need_cam = any({"cam", "embshift"} & parse_tracker(c["tracker"]) for c in configs)

    out_dir = os.path.join(HERE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    pipe = Pipeline(args.encoder, args.decoder, args.encoder_unit, args.decoder_unit)

    rows, per_frame = [], {}
    t0 = time.time()
    for vi, video in enumerate(videos):
        fdir, adir, fnames = load_video(args.davis, video)
        if args.max_frames:
            fnames = fnames[: args.max_frames]
        frames = [read_rgb(fdir, n) for n in fnames]
        anns = [read_ann(adir, n) for n in fnames]
        voids = [a == 255 for a in anns]
        objects = [int(o) for o in np.unique(anns[0]) if o not in (0, 255)]
        emb_cache = {}                         # embeddings depend only on the frame, so configs share them
        cam = camera_offsets(frames) if need_cam else None
        for obj in objects:
            for cfg in configs:
                js, fs, n_enc = track_object(frames, anns, voids, obj, cfg, pipe, emb_cache, args, cam)
                core = slice(1, len(js) - 1) if len(js) > 2 else slice(1, len(js))   # DAVIS: drop first + last
                J, F = float(np.mean(js[core])), float(np.mean(fs[core]))
                fail = float(np.mean(np.array(js[core]) < 0.5))
                rows.append(dict(config=names[id(cfg)], video=video, object=obj, frames=len(js),
                                 J=J, F=F, JF=(J + F) / 2, fail=fail, encodes=n_enc))
                per_frame[f"{names[id(cfg)]}|{video}|{obj}"] = [round(j, 4) for j in js]
        print(f"[{vi + 1}/{len(videos)}] {video}: {len(objects)} objects, {len(fnames)} frames "
              f"({time.time() - t0:.0f}s)", flush=True)

    summary = []
    for cfg in configs:
        r = [x for x in rows if x["config"] == names[id(cfg)]]
        summary.append(dict(config=names[id(cfg)], objects=len(r),
                            JF=100 * np.mean([x["JF"] for x in r]), J=100 * np.mean([x["J"] for x in r]),
                            F=100 * np.mean([x["F"] for x in r]), fail=100 * np.mean([x["fail"] for x in r]),
                            # camera frames per encoder run, over all objects (the app's realizedStride)
                            realized_stride=sum(x["frames"] for x in r) / max(1, sum(x["encodes"] for x in r))))

    md = [f"# DAVIS 2017 {args.split}: {args.tag}", "",
          f"encoder `{os.path.basename(args.encoder)}` on {args.encoder_unit}, "
          f"decoder `{os.path.basename(args.decoder)}` on {args.decoder_unit}, {len(videos)} videos"
          + (f", max {args.max_frames} frames" if args.max_frames else "")
          + (f", real-time sim {args.fps} fps / enc {args.enc_ms} ms / dec {args.dec_ms} ms" if args.fps else ""),
          "", "| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) | realized stride |",
          "|---|---|---|---|---|---|"]
    for s in summary:
        md.append(f"| {s['config']} | {s['JF']:.1f} | {s['J']:.1f} | {s['F']:.1f} | {s['fail']:.1f}% "
                  f"| {s['realized_stride']:.2f} |")
    md += ["", f"Mac timing (informational): encode p50 {np.median(pipe.encode_ms):.1f} ms, "
               f"decode p50 {np.median(pipe.decode_ms):.1f} ms"]
    text = "\n".join(md)
    print("\n" + text)

    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(dict(args=vars(args), summary=summary), fh, indent=1)
    with open(os.path.join(out_dir, "per_object.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)
    with open(os.path.join(out_dir, "per_frame.json"), "w") as fh:
        json.dump(per_frame, fh)
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
