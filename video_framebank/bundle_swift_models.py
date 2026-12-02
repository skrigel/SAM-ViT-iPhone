"""Verify and copy the exported models into Xcode's synchronized app folder."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("--replay", action="store_true", help="Also bundle the validated 18-frame replay fixtures")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent
source = ROOT / "out/coreml"
destination = ROOT.parent / "iPhone-SAM-ViT/Models/FrameBank"
manifest = json.loads((source / "bundle-manifest.json").read_text())
for name, expected in manifest["files"].items():
    path = (source / name).resolve()
    if not path.is_relative_to(source.resolve()):
        raise ValueError(f"Invalid manifest path: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Export checksum mismatch: {name}")
destination.mkdir(parents=True, exist_ok=True)
for name in ["ImageFeatures", "BoxDecoder", "TrackDecoder", "MemoryAttention", "PromptMemoryEncoder", "MemoryEncoder"]:
    shutil.copytree(source / f"{name}.mlpackage", destination / f"{name}.mlpackage", dirs_exist_ok=True)
for name in ["memory_temporal_positions.f32", "rotary_key_cos.f32", "rotary_key_sin.f32"]:
    shutil.copy2(source / name, destination / name)
print(f"Verified and bundled six models and three constants in {destination}")

if args.replay:
    fixtures = ROOT / "out/swift-fixtures"
    expected = json.loads((ROOT / "REPLAY_RESULTS.json").read_text())["fixture_sha256"]
    for name, checksum in expected.items():
        if hashlib.sha256((fixtures / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Replay checksum mismatch: {name}")
    target = ROOT.parent / "iPhone-SAM-ViT/ReplayFixtures"
    target.mkdir(parents=True, exist_ok=True)
    for name in expected:
        shutil.copy2(fixtures / name, target / name)
    print("Verified and bundled 18 replay frames")
