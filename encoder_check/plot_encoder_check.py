"""Plot 1 (hardware placement vs numerical accuracy) from the app's on-phone encoder check.

In the app: stop the camera, then Params -> Encoder accuracy check -> Run encoder check. It appends one row per
encoder / chip to Documents/encoder_check.csv (EncoderCheck.swift). This copies that file off the phone and plots the
latest run: mask accuracy against the hand-drawn outlines, with PyTorch FP32 as the reference line, next to the
encoder's median time on that chip.

  PY=../efficientvit/.venv/bin/python
  $PY encoder_check/plot_encoder_check.py --device "<iPhone name or UDID>"    # phone plugged in, unlocked
  $PY encoder_check/plot_encoder_check.py --csv path/to/encoder_check.csv     # a copy you already have
Writes encoder_check/phone/encoder_check.csv, plot1_placement_accuracy.png and plot1_table.md.
Find the device name or UDID with `xcrun xctrace list devices`.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PBXPROJ = os.path.join(os.path.dirname(HERE), "iPhone-SAM-ViT.xcodeproj", "project.pbxproj")

# One colour per compute unit (validated categorical palette, fixed order). Text stays in text colours.
CHIP = {"cpuAndGPU": ("GPU", "#257de0"), "cpuAndNeuralEngine": ("Neural Engine", "#f47230"),
        "cpuOnly": ("CPU", "#00b894"), "all": ("all (Core ML picks)", "#f2a600")}
# Hardware model codes the app records (hw.machine) -> marketing names, for titles.
MODEL_NAMES = {"iPhone18,1": "iPhone 17 Pro", "iPhone18,2": "iPhone 17 Pro Max", "iPhone18,3": "iPhone 17",
               "iPhone18,4": "iPhone Air", "iPhone17,1": "iPhone 16 Pro", "iPhone17,2": "iPhone 16 Pro Max"}
TEXT, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def bundle_id():
    """The bundle ID in the local Xcode project; it differs per teammate because of signing."""
    with open(PBXPROJ) as f:
        ids = re.findall(r"PRODUCT_BUNDLE_IDENTIFIER = ([^;]+);", f.read())
    return ids[0].strip('"') if ids else None


def pull(device, bundle, name, dest_dir, required=True):
    """Copies Documents/<name> out of the app's container. Returns the local path, or None if optional and absent."""
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, name)
    cmd = ["xcrun", "devicectl", "device", "copy", "from", "--device", device,
           "--domain-type", "appDataContainer", "--domain-identifier", bundle,
           "--source", f"Documents/{name}", "--destination", dest]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if not required:
            return None
        sys.exit(f"Copy failed (is the phone unlocked and connected, and has the check been run?):\n{r.stderr}")
    return dest


def fp32_per_object():
    """PyTorch FP32's per-object IoU vs ground truth, from the bundled manifest (for the reference row's dots)."""
    import base64
    import numpy as np
    path = os.path.join(os.path.dirname(HERE), "iPhone-SAM-ViT", "EncoderCheck", "encoder_check.json")
    if not os.path.exists(path):
        return []
    unpack = lambda b: np.unpackbits(np.frombuffer(base64.b64decode(b), np.uint8)).reshape(256, 256).astype(bool)
    out = []
    for it in json.load(open(path))["items"]:
        for o in it["objects"]:
            g, r = unpack(o["gt"])[:it["rows"], :it["cols"]], unpack(o["ref"])[:it["rows"], :it["cols"]]
            u = (g | r).sum()
            out.append(100.0 if u == 0 else 100.0 * (g & r).sum() / u)
    return out


# Plot rows. Default: the planning doc's four (FP32, FP16 GPU, FP16 ANE, FP16 ANE with the fix); --all adds the rest.
PLAN_ROWS = [("SAMImageEncoder", "cpuAndGPU"), ("SAMImageEncoder", "cpuAndNeuralEngine"),
             ("SAMImageEncoderANE", "cpuAndNeuralEngine")]
ALL_ROWS = [("SAMImageEncoder", "cpuAndGPU"), ("SAMImageEncoder", "cpuAndNeuralEngine"), ("SAMImageEncoder", "all"),
            ("SAMImageEncoder", "cpuOnly"), ("SAMImageEncoderANE", "cpuAndNeuralEngine"),
            ("SAMImageEncoderANE", "cpuAndGPU")]
VERSION = {"SAMImageEncoder": "Core ML FP16, stock", "SAMImageEncoderANE": "Core ML FP16, GELU + LiteMLA fix"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="iPhone name or UDID, as `xcrun xctrace list devices` shows it")
    ap.add_argument("--csv", help="use this encoder_check.csv instead of copying it from the phone")
    ap.add_argument("--bundle", help="app bundle ID (default: read from the Xcode project)")
    ap.add_argument("--run", help="timestamp of the run to plot (default: the latest)")
    ap.add_argument("--all", action="store_true", help="plot every variant, not just the planning doc's four rows")
    args = ap.parse_args()

    out = os.path.join(HERE, "phone")
    path = args.csv
    if not path:
        if not args.device:
            sys.exit("Pass --device (to copy from the phone) or --csv.")
        bundle = args.bundle or bundle_id()
        path = pull(args.device, bundle, "encoder_check.csv", out)
        print(f"copied encoder_check.csv from the phone to {path}")
    os.makedirs(out, exist_ok=True)

    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        sys.exit("encoder_check.csv is empty: run the check in the app first.")
    stamp = args.run or max(r["timestamp"] for r in rows)
    run = [r for r in rows if r["timestamp"] == stamp]
    ref = next(r for r in run if r["units"] == "fp32")
    tests = [r for r in run if r["units"] != "fp32"]
    device = MODEL_NAMES.get(ref["device"], ref["device"])
    # Per-object IoUs, for the dots (optional: older copies may not have them).
    objects_name = f"encoder_check_objects-{stamp}.csv"
    objects_path = os.path.join(os.path.dirname(os.path.abspath(path)), objects_name)
    if not os.path.exists(objects_path) and args.device:
        objects_path = pull(args.device, bundle, objects_name, out, required=False)
    per_object = {}
    if objects_path and os.path.exists(objects_path):
        for r in csv.DictReader(open(objects_path, newline="")):
            per_object.setdefault(r["variant"], []).append(100 * float(r["iou_gt"]))

    # Table (also the accessible view of the plot).
    md = [f"# Encoder accuracy by chip on {device} (run {stamp})", "",
          f"{ref['objects']} objects (first frames of DAVIS 2017 val, box prompts). mIoU = mask IoU against the "
          "hand-drawn outline; agreement = mask IoU against PyTorch FP32 on the same input (100 = identical).", "",
          "| Encoder, chip | mIoU vs ground truth | agreement with FP32 | encoder p50 / p90 ms | thermal | error |",
          "|---|---|---|---|---|---|",
          f"| {ref['variant']} | {float(ref['miou_gt']):.1f} | 100 | | | |"]
    for r in tests:
        md.append(f"| {r['variant']} | {r['miou_gt']} | {r['agreement_fp32']} | "
                  f"{r['encoder_p50_ms']} / {r['encoder_p90_ms']} | {r['thermal_start']} -> {r['thermal_end']} "
                  f"| {r['error']} |")
    open(os.path.join(out, "plot1_table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    ok = [r for r in tests if r["miou_gt"]]
    if not ok:
        sys.exit("No variant finished; see the error column.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    by_key = {(r["model"], r["units"]): r for r in ok}
    chosen = [by_key[k] for k in (ALL_ROWS if args.all else PLAN_ROWS) if k in by_key]
    fp32 = float(ref["miou_gt"])
    REF_GREY = "#9a9a9a"

    # Rows top to bottom: the FP32 reference, then the Core ML variants.
    names = ["PyTorch FP32\nreference"]
    colors = [REF_GREY]
    miou = [fp32]
    agree = [100.0]
    dots = [fp32_per_object()]
    for r in chosen:
        chip = CHIP.get(r["units"], (r["units"], MUTED))
        names.append(f"{VERSION.get(r['model'], r['model'])}\n{chip[0]}, {float(r['encoder_p50_ms']):.1f} ms")
        colors.append(chip[1])
        miou.append(float(r["miou_gt"]))
        agree.append(float(r["agreement_fp32"]))
        dots.append(per_object.get(r["variant"], []))
    n = len(names)
    y = np.arange(n)[::-1]                                             # first row on top

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": TEXT, "axes.edgecolor": GRID})
    # Two panels with their own axes: task accuracy, and pure numerical error against FP32.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 0.95 * n + 1.6), sharey=True,
                                 gridspec_kw={"width_ratios": [3, 2], "wspace": 0.06})
    rng = np.random.default_rng(0)
    a1.barh(y, miou, height=0.62, color=colors, edgecolor="white", linewidth=2, zorder=2)
    for yi, d in zip(y, dots):                                         # one dot per object
        if d:
            a1.scatter(d, yi + rng.uniform(-0.2, 0.2, len(d)), s=7, color=TEXT, alpha=0.35, linewidths=0, zorder=3)
    a1.axvline(fp32, color=TEXT, linestyle="--", linewidth=1, zorder=4)
    for yi, m in zip(y, miou):                                         # values in a column right of the axis
        d = round(m - fp32, 1)
        delta = "" if m == fp32 else f"  ({'±' if d == 0 else '+' if d > 0 else '−'}{abs(d):.1f})"
        a1.text(103, yi, f"{m:.1f}{delta}", va="center", ha="left", fontsize=10, color=TEXT)
    a1.set_xlim(0, 122)
    a1.set_xticks(range(0, 101, 20))
    a1.set_title("Segmentation accuracy\nmIoU vs ground truth (%)", loc="left", fontsize=10, color=TEXT)
    a1.set_yticks(y, names)

    a2.barh(y, agree, height=0.62, color=colors, edgecolor="white", linewidth=2, zorder=2)
    for yi, a in zip(y, agree):
        a2.text(103, yi, f"{a:.1f}", va="center", ha="left", fontsize=10, color=TEXT)
    a2.set_xlim(0, 122)
    a2.set_xticks(range(0, 101, 20))
    a2.set_title("Numerical agreement\nmask IoU vs PyTorch FP32 (%)", loc="left", fontsize=10, color=TEXT)

    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    used = [u for u in CHIP if any(r["units"] == u for r in chosen)]
    handles = [Patch(color=REF_GREY, label="PyTorch FP32")] + [Patch(color=CHIP[u][1], label=CHIP[u][0]) for u in used]
    # Title, then the legend on its own line under it, then the panels: fixed inch offsets so nothing overlaps
    # whatever the number of rows.
    height = fig.get_figheight()
    fig.subplots_adjust(top=1 - 1.35 / height)
    fig.suptitle(f"Encoder: hardware placement vs numerical accuracy ({device})", x=0.01, y=1 - 0.12 / height,
                 ha="left", va="top", fontsize=13)
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, handlelength=1.2,
               bbox_to_anchor=(0.005, 1 - 0.45 / height))
    note = (f"{ref['objects']} objects, first frames of DAVIS 2017 val, box prompts. Same app pipeline in every row; "
            "only the encoder and its chip change (decoder on the GPU).\n"
            "Dots: single objects. Dashed line: PyTorch FP32. ms: encoder median on the phone. "
            "(±x): mIoU change against FP32.")
    fig.text(0.01, 0.2 / height, note, color=MUTED, fontsize=8, va="top")
    png = os.path.join(out, "plot1_placement_accuracy.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"\nwrote {png}")

if __name__ == "__main__":
    main()
