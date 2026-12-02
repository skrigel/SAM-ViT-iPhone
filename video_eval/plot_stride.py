"""Plot 3 (tracking quality vs encoder stride): DAVIS J&F against realized stride, fixed vs adaptive policies.

Reads an eval_davis.py result with fixed strides and adaptive ones ("aF-S"), e.g.
  $PY video_eval/eval_davis.py --tag adaptive_stride --trackers old+motion+reid --reid_taus 0.8 \\
      --strides 1,2,4,a1-4,a1-8
  $PY video_eval/plot_stride.py --tag adaptive_stride
Writes video_eval/results/<tag>/plot3_stride.png and plot3_table.md (summary + best and worst sequences).

Realized stride = camera frames per encoder run over all of DAVIS (fixed N gives exactly N; adaptive lands where its
controller put it). Encoder rate on the phone = camera Hz / realized stride.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "encoder_check"))
from plot_encoder_check import GRID, MUTED, TEXT  # noqa: E402

FIXED_COLOR, ADAPTIVE_COLOR = "#257de0", "#f47230"      # categorical slots 1 and 2 (validated palette)


def stride_of(config):
    return re.search(r"/s([^/]+)/", config).group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--camera_hz", type=float, default=24, help="for the Hz labels (DAVIS: 24; phone: 30)")
    ap.add_argument("--table_policy", default="a1-4", help="policy for the best/worst sequence table")
    ap.add_argument("--policies", default="1,2,4,a1-4", help="strides to plot (default: the planning doc's four)")
    args = ap.parse_args()
    out = os.path.join(HERE, "results", args.tag)
    summary = json.load(open(os.path.join(out, "summary.json")))["summary"]
    rows = list(csv.DictReader(open(os.path.join(out, "per_object.csv"), newline="")))

    pts = []
    for s in summary:
        st = stride_of(s["config"])
        if st not in args.policies.split(","):
            continue
        pts.append(dict(stride=st, adaptive=st.startswith("a"), x=s["realized_stride"], jf=s["JF"], fail=s["fail"],
                        label=(f"adaptive {st[1:].replace('-', '–')}" if st.startswith("a") else f"fixed {st}")))

    # Per-sequence J&F (mean over a video's objects) for the chosen policy, as in the planning doc's table.
    per_seq = defaultdict(list)
    for r in rows:
        if stride_of(r["config"]) == args.table_policy:
            per_seq[r["video"]].append(100 * float(r["JF"]))
    seq = sorted(((v, float(np.mean(j))) for v, j in per_seq.items()), key=lambda t: -t[1])

    md = [f"# Tracking quality vs encoder stride ({args.tag})", "",
          "DAVIS 2017 val, 61 objects, box start, app tracker (motion + re-ID), offline. Realized stride = camera "
          f"frames per encoder run; Hz at {args.camera_hz:g} fps camera.", "",
          "| policy | realized stride | encoder Hz | J&F | frames lost |", "|---|---|---|---|---|"]
    for p in sorted(pts, key=lambda p: p["x"]):
        md.append(f"| {p['label']} | {p['x']:.2f} | {args.camera_hz / p['x']:.1f} | {p['jf']:.1f} | {p['fail']:.1f}% |")
    if seq:
        md += ["", f"Per sequence, {args.table_policy} (best 4, worst 3):", "", "| DAVIS sequence | J&F |", "|---|---|"]
        md += [f"| {v} | {j:.1f} |" for v, j in seq[:4] + seq[-3:]]
    text = "\n".join(md) + "\n"
    open(os.path.join(out, "plot3_table.md"), "w").write(text)
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    fixed = sorted([p for p in pts if not p["adaptive"]], key=lambda p: p["x"])
    adapt = [p for p in pts if p["adaptive"]]
    ax.plot([p["x"] for p in fixed], [p["jf"] for p in fixed], color=FIXED_COLOR, linewidth=2, zorder=2)
    ax.scatter([p["x"] for p in fixed], [p["jf"] for p in fixed], s=80, color=FIXED_COLOR, edgecolors="white",
               linewidths=2, zorder=3)
    ax.scatter([p["x"] for p in adapt], [p["jf"] for p in adapt], s=120, marker="D", color=ADAPTIVE_COLOR,
               edgecolors="white", linewidths=2, zorder=4)
    for p in pts:   # fixed: label below-right of the point; adaptive: below, clear of the fixed line
        ax.annotate(f"{p['label']}\n{p['jf']:.1f} J&F, {args.camera_hz / p['x']:.1f} Hz", (p["x"], p["jf"]),
                    xytext=(0, -14) if p["adaptive"] else (9, -8), textcoords="offset points", fontsize=9,
                    color=TEXT, va="top", ha="center" if p["adaptive"] else "left", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    xmax = max(p["x"] for p in pts)
    ax.set_xlim(0.7, xmax + 0.9)
    lo = min(p["jf"] for p in pts)
    ax.set_ylim(max(0, lo - 10), max(p["jf"] for p in pts) + 6)
    ax.set_xticks(range(1, int(np.ceil(xmax)) + 1))
    ax.set_xlabel(f"realized stride (camera frames per encoder run; encoder Hz = {args.camera_hz:g} / stride)")
    ax.set_ylabel("DAVIS 2017 val J&F")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Line2D([], [], color=FIXED_COLOR, marker="o", markersize=8, linewidth=2, label="fixed stride"),
                       Line2D([], [], color=ADAPTIVE_COLOR, marker="D", markersize=8, linestyle="",
                              label="adaptive stride (app controller)")],
              loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Tracking quality vs encoder stride", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, -0.02, "DAVIS 2017 val, 61 objects, start from the box around the first-frame mask; the app's "
             "tracker (motion prediction + re-identification), offline (no dropped frames).\nAdaptive: the app's "
             "StrideController, driven by box motion and the decoder's predicted IoU, ported in eval_davis.py.",
             fontsize=8, color=MUTED, va="top")
    png = os.path.join(out, "plot3_stride.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
