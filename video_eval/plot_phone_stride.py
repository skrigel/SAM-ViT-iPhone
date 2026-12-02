"""Plot 3 checked on the phone: what each stride policy actually did on the iPhone 17 Pro.

Reads the app's per-frame CSVs (Documents/frames-*.csv, copied into video_eval/results/phone_runs/) for
fixed strides 1, 2, 4 and adaptive 1-4, all with the ANE-safe encoder on the Neural Engine at 30 Hz.
The phone has no ground truth, so there is no J&F here: that stays the offline DAVIS number in plot 3.
What the phone can show is where each policy really lands and what it costs per run.

  $PY video_eval/plot_phone_stride.py            # PY=../efficientvit/.venv/bin/python
Writes, in video_eval/results/phone_runs/:
  phone_stride_summary.png  realized stride (phone vs DAVIS), encoder time per run, frames handled per second
  phone_adaptive_trace.png  the adaptive run over time: realized stride and the box-motion signal driving it
  phone_stride_table.md     the same numbers as a table

Pauses (gaps > 0.3 s between frames, e.g. redrawing the box) are left out of every rate.
"""

import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "encoder_check"))
from plot_encoder_check import GRID, MUTED, TEXT  # noqa: E402

RUNS = os.path.join(HERE, "results", "phone_runs")
DAVIS = os.path.join(HERE, "results", "adaptive_stride_best", "summary.json")
FIXED_COLOR, ADAPTIVE_COLOR = "#257de0", "#f47230"     # same as plot 3
CAMERA_HZ = 30.0
PAUSE_S = 0.3
STAGE_COLORS = {"encoder": "#4d4d4d", "decoder": "#8f8f8f", "other": "#cfcfcf"}


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def policy_of(path):
    """frames-...-stride2-box.csv -> '2'; frames-...-adaptive1-4-box.csv -> 'a1-4' (eval_davis.py naming)."""
    name = os.path.basename(path)
    m = re.search(r"-stride(\d+)-", name)
    if m:
        return m.group(1)
    m = re.search(r"-adaptive(\d+)-(\d+)-", name)
    return f"a{m.group(1)}-{m.group(2)}"


def summarize(rows):
    t = np.array([float(r["t_s"]) for r in rows])
    dt = np.diff(t)
    active = dt[dt <= PAUSE_S].sum()
    enc = [r for r in rows if r["encoded"] == "1"]
    enc_ms = np.array([float(r["encoder_ms"]) for r in enc])
    return dict(
        active_s=active,
        frames=len(rows),
        encodes=len(enc),
        enc_hz=len(enc) / active,
        realized=CAMERA_HZ * active / len(enc),          # camera frames per encoder run
        fps=len(rows) / active,
        enc_p10=np.percentile(enc_ms, 10), enc_p50=np.percentile(enc_ms, 50), enc_p90=np.percentile(enc_ms, 90),
        dec_p50=np.percentile([float(r["decoder_ms"]) for r in rows], 50),
        dropped=int(rows[-1]["dropped"]) - int(rows[0]["dropped"]),
    )

def stage_times(rows):
    """Per-stage ms: median over frames where the encoder ran, and total per second of active (non-paused) video."""
    rows = rows[1:]                                  # first frame includes model warm-up (1.7 s for the frame bank)
    t = np.array([float(r["t_s"]) for r in rows])
    dt = np.r_[np.diff(t), 0.0]
    active = dt <= PAUSE_S                           # a frame followed by a pause is still counted once
    act_s = dt[dt <= PAUSE_S].sum()
    col = lambda k: np.array([float(r[k]) for r in rows])
    enc, dec, tot = col("encoder_ms"), col("decoder_ms"), col("total_ms")
    other = np.maximum(tot - enc - dec, 0)           # preprocess, mask + box, bookkeeping
    ran = np.array([r["encoded"] == "1" for r in rows])
    per_frame = {"encoder": np.median(enc[ran]), "decoder": np.median(dec[ran]), "other": np.median(other[ran])}
    per_sec = {k: v[active].sum() / act_s for k, v in (("encoder", enc), ("decoder", dec), ("other", other))}
    return per_frame, per_sec


def davis_realized():
    out = {}
    if os.path.exists(DAVIS):
        for s in json.load(open(DAVIS))["summary"]:
            out[re.search(r"/s([^/]+)/", s["config"]).group(1)] = (s["realized_stride"], s["JF"])
    return out


def label(p):
    return f"adaptive {p[1:].replace('-', '–')}" if p.startswith("a") else f"fixed {p}"


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    files = sorted(glob.glob(os.path.join(RUNS, "frames-*.csv")))
    runs = {policy_of(f): (f, load(f)) for f in files}
    stats = {p: summarize(rows) for p, (_, rows) in runs.items()}
    davis = davis_realized()
    order = sorted(stats, key=lambda p: (p.startswith("a"), stats[p]["realized"]))   # fixed strides first, then adaptive

    md = ["# Stride policies on the iPhone 17 Pro (ANE-safe encoder on the Neural Engine, 30 Hz camera)", "",
          "Pauses over 0.3 s left out. Realized stride = camera frames per encoder run. "
          "J&F is the offline DAVIS value from plot 3 (the phone has no ground truth).", "",
          "| policy | realized stride (phone) | realized stride (DAVIS) | DAVIS J&F | encoder runs/s | "
          "encoder ms p50 (p10–p90) | decoder ms p50 | frames handled/s | frames dropped |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in order:
        s = stats[p]
        dr, jf = davis.get(p, (float("nan"), float("nan")))
        md.append(f"| {label(p)} | {s['realized']:.2f} | {dr:.2f} | {jf:.1f} | {s['enc_hz']:.1f} | "
                  f"{s['enc_p50']:.1f} ({s['enc_p10']:.1f}–{s['enc_p90']:.1f}) | {s['dec_p50']:.1f} | "
                  f"{s['fps']:.1f} | {s['dropped']} |")
    text = "\n".join(md) + "\n"
    open(os.path.join(RUNS, "phone_stride_table.md"), "w").write(text)
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID})
    colors = [ADAPTIVE_COLOR if p.startswith("a") else FIXED_COLOR for p in order]
    xs = np.arange(len(order))
    names = [label(p) + (f"\n{davis[p][1]:.1f} J&F" if p in davis else "") for p in order]
    stages = {p: stage_times(runs[p][1])[1] for p in order}
    from matplotlib.patches import Patch

    # ---- Figure 1: three small multiples sharing the policy axis ------------------------------------------------
    fig, grid = plt.subplots(2, 2, figsize=(12, 8.6))
    axes = grid.ravel()

    ax = axes[0]   # realized stride: phone (filled) vs DAVIS offline (hollow)
    for x, p, c in zip(xs, order, colors):
        s = stats[p]
        if p in davis:
            ax.scatter(x, davis[p][0], s=90, facecolors="white", edgecolors=c, linewidths=2, zorder=3)
        ax.scatter(x, s["realized"], s=60, color=c, edgecolors="white", linewidths=1.5, zorder=4)
        ax.annotate(f"{s['realized']:.2f}", (x, s["realized"]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_ylim(0, 4.6)
    ax.set_ylabel("realized stride (camera frames per encoder run)")
    ax.set_title("Where each policy lands", loc="left", fontsize=11)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=7, label="phone"),
                       Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=MUTED,
                              markeredgewidth=2, markersize=8, label="DAVIS offline (plot 3)")],
              loc="upper left", frameon=False, fontsize=9)

    ax = axes[1]   # encoder time per run: median with p10-p90
    for x, p, c in zip(xs, order, colors):
        s = stats[p]
        ax.vlines(x, s["enc_p10"], s["enc_p90"], color=c, linewidth=2, zorder=2)
        ax.scatter(x, s["enc_p50"], s=60, color=c, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(f"{s['enc_p50']:.1f} ms", (x, s["enc_p50"]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_ylim(0, 45)
    ax.set_ylabel("encoder ms per run (dot = median, bar = p10–p90)")
    ax.set_title("Cost of one encoder run", loc="left", fontsize=11)

    ax = axes[2]   # frames handled per second vs the 30 Hz camera
    ax.bar(xs, [stats[p]["fps"] for p in order], width=0.55, color=colors, zorder=2)
    for x, p in zip(xs, order):
        ax.annotate(f"{stats[p]['fps']:.1f}", (x, stats[p]["fps"]), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=9, color="white")
    ax.axhline(CAMERA_HZ, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    ax.annotate("camera 30 Hz", (xs[-1] + 0.35, CAMERA_HZ), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=8, color=MUTED)
    ax.set_ylim(0, 34)
    ax.set_ylabel("frames handled per second")
    ax.set_title("Keeping up with the camera", loc="left", fontsize=11)

    ax = axes[3]   # compute per second of video, by stage (time on all chips added up)
    bottom = np.zeros(len(order))
    for stage in ("encoder", "decoder", "other"):
        vals = np.array([stages[p][stage] for p in order])
        ax.bar(xs, vals, bottom=bottom, width=0.55, color=STAGE_COLORS[stage], edgecolor="white", linewidth=2,
               zorder=2)
        for x, b, v in zip(xs, bottom, vals):
            if v >= 80:
                ax.text(x, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if stage != "other" else TEXT, zorder=3)
        bottom += vals
    for x, tot in zip(xs, bottom):
        ax.annotate(f"{tot:.0f}", (x, tot), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9,
                    color=TEXT)
    ax.axhline(1000, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    ax.set_ylim(0, 1250)
    ax.set_ylabel("ms of compute per second of video")
    ax.set_title("Total compute (dashed = 1 s)", loc="left", fontsize=11)
    ax.legend(handles=[Patch(color=STAGE_COLORS[k], label=k) for k in ("encoder", "decoder", "other")],
              loc="upper right", ncol=3, frameon=False, fontsize=8)

    for ax in axes:
        ax.set_xticks(xs, names)
        ax.set_xlim(-0.5, len(order) - 0.3)
        style(ax)
    fig.suptitle("Stride policies on the iPhone 17 Pro", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, -0.01, "ANE-safe EfficientViT-SAM-L0 encoder on the Neural Engine, decoder on the GPU, 30 Hz "
             "camera, box prompt. Pauses over 0.3 s left out.\nJ&F under each policy: offline DAVIS 2017 val (plot 3); "
             "the phone has no ground truth. Total compute adds up time on all chips; it is not energy.\n"
             "One run of about 50 s per policy on handheld, uncontrolled scenes: differences of a few ms are within "
             "noise; trust only the large effects.", fontsize=8, color=MUTED, va="top")
    fig.tight_layout()
    png = os.path.join(RUNS, "phone_stride_summary.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"wrote {png}")

    # ---- Figure 2: the adaptive run over time -----------------------------------------------------------------
    ad = next((p for p in order if p.startswith("a")), None)
    if ad is None:
        return
    rows = runs[ad][1]
    t = np.array([float(r["t_s"]) for r in rows])
    t -= t[0]
    rs = np.array([float(r["realized_stride"]) for r in rows])
    motion = np.array([float(r["motion"]) for r in rows])
    brk = np.r_[False, np.diff(t) > PAUSE_S]       # break the line at pauses instead of drawing across them
    valid = rs > 0                                 # the app resets its estimate to 0 after a pause

    def gapped(y, keep):
        y = np.where(keep, y, np.nan).astype(float)
        y[brk] = np.nan
        return y

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k in (1, 2, 4):
        a1.axhline(k, color=GRID, linewidth=1.2, zorder=1)
        a1.annotate(f"fixed {k}", (t[-1], k), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=MUTED)
    a1.plot(t, gapped(rs, valid), color=ADAPTIVE_COLOR, linewidth=2, zorder=3)
    a1.set_ylim(0.8, 4.4)
    a1.set_yticks([1, 2, 3, 4])
    a1.set_ylabel("realized stride")
    a1.set_title(f"{label(ad)} on the phone: average {stats[ad]['realized']:.2f} camera frames per encoder run",
                 loc="left", fontsize=11)
    a2.plot(t, gapped(motion, np.ones_like(valid)), color=MUTED, linewidth=1.2)
    a2.set_ylim(0, min(1.0, np.nanmax(motion) * 1.05))
    a2.set_ylabel("box motion")
    a2.set_xlabel("time (s); line breaks = pauses")
    for ax in (a1, a2):
        style(ax)
    fig.suptitle("The adaptive controller over time", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, -0.02, "Realized stride is the app's own running estimate. Box motion is the signal the "
             "controller reads (clipped at 1.0). The stride climbs toward 4 when the box is still and drops back to 1 when it moves.",
             fontsize=8, color=MUTED, va="top")
    fig.tight_layout()
    png = os.path.join(RUNS, "phone_adaptive_trace.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
