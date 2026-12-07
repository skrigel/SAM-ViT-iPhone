"""Pull the app's run summaries off the iPhone and turn them into real-time simulation settings.

The app appends one row per recorded run to Documents/runs.csv (Telemetry.swift). This copies that file to
video_eval/phone/runs.csv, prints the encoder and decoder latencies per configuration, and prints the
eval_davis.py command that replays DAVIS at those latencies.

  python3 video_eval/phone_timings.py --device "<your iPhone's name or UDID>"   # phone plugged in (or on Wi-Fi)
  python3 video_eval/phone_timings.py --csv path/to/runs.csv                    # a copy you already have

Find the name or UDID with `xcrun xctrace list devices`. Only the standard library is needed.
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PBXPROJ = os.path.join(os.path.dirname(HERE), "iPhone-SAM-ViT.xcodeproj", "project.pbxproj")


def bundle_id():
    """The bundle ID in the local Xcode project; it differs per teammate because of signing."""
    with open(PBXPROJ) as f:
        ids = re.findall(r"PRODUCT_BUNDLE_IDENTIFIER = ([^;]+);", f.read())
    return ids[0].strip('"') if ids else None


def pull(device, bundle, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    cmd = ["xcrun", "devicectl", "device", "copy", "from", "--device", device,
           "--domain-type", "appDataContainer", "--domain-identifier", bundle,
           "--source", "Documents/runs.csv", "--destination", dest]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Copy failed (is the phone unlocked and connected, and has the app recorded a run?):\n{r.stderr}")


def num(row, key):
    try:
        return float(row.get(key) or 0)
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", help="iPhone name or UDID, as `xcrun xctrace list devices` shows it")
    ap.add_argument("--csv", help="use this runs.csv instead of copying it from the phone")
    ap.add_argument("--bundle", help="app bundle ID (default: read from the Xcode project)")
    ap.add_argument("--fps", type=float, default=24, help="frame rate for the simulation (DAVIS is 24)")
    args = ap.parse_args()

    path = args.csv
    if not path:
        if not args.device:
            sys.exit("Pass --device (to copy from the phone) or --csv.")
        bundle = args.bundle or bundle_id()
        path = os.path.join(HERE, "phone", "runs.csv")
        pull(args.device, bundle, path)
        print(f"copied runs.csv from the phone to {path}\n")

    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if num(r, "frames") > 0]
    if not rows:
        sys.exit("runs.csv has no recorded runs yet. In the app, record a run (with a box drawn), then stop it.")

    # One line per configuration: which encoder (the frame-bank mode has its own name), on which chips.
    groups = defaultdict(list)
    for r in rows:
        groups[(r["encoder_model"], r["encoder_units"], r["decoder_units"], r["stride"])].append(r)

    print("| encoder | enc units | dec units | stride | runs | frames | encoder p50 / p90 ms | decoder p50 ms "
          "| total p50 ms | fps p50 | thermal (start -> end) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    commands = []
    for (model, eu, du, stride), rs in sorted(groups.items()):
        frames = int(sum(num(r, "frames") for r in rs))
        enc50 = statistics.median(num(r, "encoder_p50") for r in rs)
        enc90 = statistics.median(num(r, "encoder_p90") for r in rs)
        # The decoder column includes mask -> box; for the frame bank it is memory attention + decoder + memory encoder.
        dec50 = statistics.median(num(r, "decoder_p50") + num(r, "maskbox_p50") for r in rs)
        tot50 = statistics.median(num(r, "total_p50") for r in rs)
        fps50 = statistics.median(num(r, "fps_p50") for r in rs)
        thermal = f"{rs[0]['thermal_start']} -> {rs[-1]['thermal_end']}"
        print(f"| {model} | {eu} | {du} | {stride} | {len(rs)} | {frames} | {enc50:.1f} / {enc90:.1f} | {dec50:.1f} "
              f"| {tot50:.1f} | {fps50:.1f} | {thermal} |")
        if "FrameBank" not in model:
            tag = re.sub(r"[^A-Za-z0-9]+", "_", f"phone_{model}_{eu}").strip("_").lower()
            commands.append(f"$PY video_eval/eval_davis.py --tag {tag} --trackers old,old+motion+reid --reid_taus 0.8 "
                            f"--strides 1,2,4 --fps {args.fps:g} --enc_ms {enc50:.1f} --dec_ms {dec50:.1f}")

    if commands:
        print("\nReplay DAVIS at these latencies (frames that arrive while the phone is busy are dropped):\n")
        print("PY=../efficientvit/.venv/bin/python")
        print("\n".join(commands))
    if any("FrameBank" in k[0] for k in groups):
        print("\nFrame-bank rows: eval_davis.py does not run the frame bank, so send those numbers to Sophia.")


if __name__ == "__main__":
    main()
