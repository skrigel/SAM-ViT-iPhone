"""Build and exercise the production Swift tracker without needing an iOS SDK."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
APP = REPO / "iPhone-SAM-ViT"
OUT = ROOT / "out/swift-validation"
FIXTURES = ROOT / "out/swift-fixtures"
IMAGES = ROOT / "out/image-fixtures"
for path in (OUT, FIXTURES, IMAGES):
    path.mkdir(parents=True, exist_ok=True)

for i, path in enumerate(sorted((ROOT / "out/reference_frames").glob("*.jpg"))):
    np.asarray(Image.open(path).convert("RGB")).tofile(FIXTURES / f"rgb_{i:03}.bin")
np.load(ROOT / "out/golden/image_000.npz")["image"].tofile(FIXTURES / "image_000.f32")
rng = np.random.default_rng(2481)
for w, h in [(720, 1280), (37, 19), (1, 1), (1024, 1024), (2048, 1025)]:
    raw = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    raw.tofile(IMAGES / f"{w}x{h}.rgb")
    resized = np.asarray(Image.fromarray(raw).resize((1024, 1024))).astype(np.float32) / 255
    normalized = (resized - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    normalized.transpose(2, 0, 1).copy().tofile(IMAGES / f"{w}x{h}.f32")

core = ["FrameBankState.swift", "FrameBankTracker.swift", "FrameBankImage.swift"]
cases = [
    ("StateCheck", core[:1], []),
    ("TensorCheck", core[:2], []),
    ("ImageCheck", core, [str(IMAGES)]),
    ("WorkerCheck", core + ["FrameWorker.swift", "StridePolicy.swift", "MotionDetector.swift", "Signposts.swift"], []),
    ("NativeCheck", core, [str(FIXTURES), str(ROOT / "out/coreml"), str(OUT)]),
]
for name, sources, args in cases:
    executable = OUT / name
    subprocess.run(["swiftc", "-O", "-module-cache-path", str(OUT / "module-cache"),
                    *[str(APP / p) for p in sources], str(ROOT / "tests" / f"{name}.swift"),
                    "-o", str(executable)], check=True)
    result = subprocess.run([str(executable), *args], check=True, text=True, capture_output=True)
    (OUT / f"{name}.log").write_text(result.stdout + result.stderr)
    print(result.stdout, flush=True)

ious = []
for i in range(18):
    actual = np.fromfile(OUT / f"mask_{i:03}.bin", np.uint8).reshape(720, 1280) > 0
    expected = np.asarray(Image.open(ROOT / f"out/golden/mask_{i:03}.png")) > 0
    iou = float((actual & expected).sum() / max(1, (actual | expected).sum()))
    assert iou >= .99, (i, iou)
    ious.append(iou)
report = {
    "platform": "macOS native Swift", "compute_units": "CPU_ONLY", "frames": 18,
    "min_iou": min(ious), "mean_iou": float(np.mean(ious)), "ious": ious,
    "preprocess_checks": "exact on reference frame and five synthetic geometries, including BGRA stride",
    "state_checks": "40 entries: packing, eviction, pointer order, bfloat16 ties, invalid entry, reset",
    "worker_checks": "clear, same-box reselect, mode change during inference, queued result invalidation",
    "reset_replay_max_error": 0,
    "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [*(APP / n for n in core + ["FrameWorker.swift"]), *sorted((ROOT / "tests").glob("*.swift"))]},
    "limitations": ["This runner validates macOS parity, not phone behavior; see results/iphone for separate device evidence", "One 18-frame clip; not a DAVIS benchmark"],
}
(OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
print("PASS: minimum IoU", min(ious))
