"""The plain tracker (stride policies) next to the frame bank: tracking quality and where the time goes.

  $PY video_eval/plot_tracker_compare.py            # PY=../efficientvit/.venv/bin/python
Writes, in video_eval/results/phone_runs/:
  tracker_quality_vs_stride.png  DAVIS J&F against camera frames per encoder run, both trackers
  tracker_time_breakdown.png     iPhone time per frame and per second of video, split by stage
  tracker_compare_table.md       the numbers behind both

Inputs:
  video_eval/results/adaptive_stride_best/summary.json   plain tracker on DAVIS (plot 3), fixed 1/2/4 and adaptive 1-4
  framebank_check/results/{offline,rt24_50ms,rt24_100ms,rt24_150ms}/summary.md   frame bank on DAVIS. The real-time
      runs (24 fps, 50/100/150 ms per frame) let the frame bank see every 2nd/3rd/4th frame; skipped frames keep the
      last mask. The plain tracker instead runs its decoder on every frame and only skips the encoder.
  video_eval/results/phone_runs/frames-*.csv              plain tracker on the phone (ANE-safe encoder on the ANE)
  video_eval/results/phone_runs/framebank/frames-20261202-173611-*.csv   frame bank on the phone (Release build, GPU)
"""

import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from plot_phone_stride import STAGE_COLORS, RUNS, label, load, policy_of, stage_times, summarize  # noqa: E402
from plot_encoder_check import GRID, MUTED, TEXT  # noqa: E402

FIXED_COLOR, ADAPTIVE_COLOR, BANK_COLOR = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (validated)
DAVIS_PLAIN = os.path.join(HERE, "results", "adaptive_stride_best", "summary.json")
BANK_DIR = os.path.join(REPO, "framebank_check", "results")
BANK_RUNS = {"offline": 0, "rt24_50ms": 50, "rt24_100ms": 100, "rt24_150ms": 150}   # tag -> ms per frame
BANK_PHONE = os.path.join(RUNS, "framebank", "frames-20261202-173611-stride1-box.csv")


def bank_davis():
    """Frame bank J&F at each realized stride, from the real-time sim (same frame schedule as eval_framebank_davis)."""
    sys.path.insert(0, os.path.join(REPO, "framebank_check"))
    from eval_framebank_davis import processed_frames
    pts = []
    for tag, cost in BANK_RUNS.items():
        text = open(os.path.join(BANK_DIR, tag, "summary.md")).read()
        jf = float(re.search(r"\| frame bank[^|]*\| ([\d.]+) \|", text).group(1))
        n = 1000                                    # stride is the steady-state ratio, independent of video length
        stride = 1.0 if cost == 0 else n / len(processed_frames(n, 24, cost)[0])
        pts.append(dict(tag=tag, cost=cost, x=stride, jf=jf))
    return pts


def plain_davis():
    out = {}
    for s in json.load(open(DAVIS_PLAIN))["summary"]:
        out[re.search(r"/s([^/]+)/", s["config"]).group(1)] = (s["realized_stride"], s["JF"])
    return out




def main():
    plain = plain_davis()
    bank = bank_davis()
    files = sorted(glob.glob(os.path.join(RUNS, "frames-*.csv")))
    runs = {policy_of(f): load(f) for f in files}
    order = sorted(runs, key=lambda p: (p.startswith("a"), summarize(runs[p])["realized"]))
    bank_rows = load(BANK_PHONE)
    bank_phone = summarize(bank_rows[1:])

    names = [label(p) for p in order] + ["frame bank"]
    stats = [summarize(runs[p]) for p in order] + [bank_phone]
    stages = [stage_times(runs[p]) for p in order] + [stage_times(bank_rows)]

    md = ["# Plain tracker vs frame bank", "",
          "## DAVIS 2017 val J&F by camera frames per encoder run", "",
          "| tracker | frames per encoder run | J&F |", "|---|---|---|"]
    md += [f"| plain, {label(p)} | {plain[p][0]:.2f} | {plain[p][1]:.1f} |" for p in order if p in plain]
    for b in bank:
        how = "offline" if b["cost"] == 0 else f"real-time sim {b['cost']} ms/frame"
        md.append(f"| frame bank, {how} | {b['x']:.2f} | {b['jf']:.1f} |")
    md += ["", "## iPhone 17 Pro, 30 Hz camera (medians over frames where the encoder ran; per second = summed "
           "over active video)", "",
           "| tracker | encoder chip | frames per encoder run | frames handled/s | ms per frame: encoder / decoder "
           "(+memory) / other | ms of compute per second of video: encoder / decoder / other |",
           "|---|---|---|---|---|---|"]
    for n, s, (pf, ps) in zip(names, stats, stages):
        chip = "GPU" if n == "frame bank" else "Neural Engine"
        md.append(f"| {n} | {chip} | {s['realized']:.2f} | {s['fps']:.1f} | "
                  f"{pf['encoder']:.1f} / {pf['decoder']:.1f} / {pf['other']:.1f} | "
                  f"{ps['encoder']:.0f} / {ps['decoder']:.0f} / {ps['other']:.0f} |")
    text = "\n".join(md) + "\n"
    open(os.path.join(RUNS, "tracker_compare_table.md"), "w").write(text)
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID})

    # ---- Figure 1: quality vs stride, both trackers ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    fixed = [plain[p] for p in ("1", "2", "4") if p in plain]
    ax.plot([x for x, _ in fixed], [j for _, j in fixed], color=FIXED_COLOR, linewidth=2, zorder=2)
    ax.scatter([x for x, _ in fixed], [j for _, j in fixed], s=80, color=FIXED_COLOR, edgecolors="white",
               linewidths=2, zorder=3)
    if "a1-4" in plain:
        ax.scatter(*plain["a1-4"], s=120, marker="D", color=ADAPTIVE_COLOR, edgecolors="white", linewidths=2, zorder=4)
    ax.plot([b["x"] for b in bank], [b["jf"] for b in bank], color=BANK_COLOR, linewidth=2, zorder=2)
    ax.scatter([b["x"] for b in bank], [b["jf"] for b in bank], s=80, marker="s", color=BANK_COLOR,
               edgecolors="white", linewidths=2, zorder=3)

    def note(x, y, s, dx, dy, ha="left"):
        ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=TEXT, ha=ha,
                    va="center", zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1))

    for x, j in fixed:                              # plain labels above its points, frame bank below (lines cross)
        note(x, j, f"{j:.1f}", 0, 15, "center")
    if "a1-4" in plain:
        note(*plain["a1-4"], f"adaptive 1–4\n{plain['a1-4'][1]:.1f}", 10, -14)
    for b in bank:
        note(b["x"], b["jf"], f"{b['jf']:.1f}", 0, 14 if b["cost"] == 0 else -15, "center")
    # Where each tracker actually runs on the phone.
    xb = bank_phone["realized"]
    jb = np.interp(xb, [b["x"] for b in bank], [b["jf"] for b in bank])
    ax.scatter(xb, jb, s=380, facecolors="none", edgecolors=BANK_COLOR, linewidths=1.5, zorder=1)
    note(xb, jb, f"frame bank on the phone:\n{stats[-1]['fps']:.0f} frames/s, so 1 camera frame in "
         f"{xb:.0f}", -22, -32, "right")
    b1 = bank[0]
    note(b1["x"], b1["jf"], "frame bank if it kept up\nwith every frame (offline)", 12, 4)

    ax.set_xlim(0.6, 4.6)
    ax.set_ylim(25, 78)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("camera frames per encoder run (1 = encoder on every frame)")
    ax.set_ylabel("DAVIS 2017 val J&F")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], color=FIXED_COLOR, marker="o", markersize=8, linewidth=2,
               label="plain tracker, fixed stride (ANE, keeps up at 30 Hz)"),
        Line2D([], [], color=ADAPTIVE_COLOR, marker="D", markersize=8, linestyle="", label="plain tracker, adaptive"),
        Line2D([], [], color=BANK_COLOR, marker="s", markersize=8, linewidth=2, label="frame bank (GPU)")],
        loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Memory helps only if the tracker keeps up", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, -0.02,
             "DAVIS 2017 val, 61 objects, box start. Plain tracker: decoder on every frame, encoder every N frames, box "
             "moved by motion in between (plot 3, offline).\nFrame bank: offline, then real-time sims at 24 fps and "
             "50/100/150 ms per frame, which see every 2nd/3rd/4th frame; skipped frames keep the last mask.\n"
             "Circle: where the frame bank runs on the iPhone 17 Pro (Release build, "
             f"{stages[-1][0]['encoder'] + stages[-1][0]['decoder'] + stages[-1][0]['other']:.0f} ms per frame, "
             "30 Hz camera).", fontsize=8, color=MUTED, va="top")
    png = os.path.join(RUNS, "tracker_quality_vs_stride.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"wrote {png}")

    # ---- Figure 2: where the time goes ------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    ys = np.arange(len(names))[::-1]
    titles = ("One frame where the encoder runs (ms, median)", "Compute per second of video (ms, all chips; dashed = 1 s)")
    for ax, which, title in zip(axes, (0, 1), titles):
        left = np.zeros(len(names))
        for stage in ("encoder", "decoder", "other"):
            vals = np.array([st[which][stage] for st in stages])
            ax.barh(ys, vals, left=left, height=0.6, color=STAGE_COLORS[stage], edgecolor="white", linewidth=2,
                    zorder=2)
            for y, l, v in zip(ys, left, vals):
                if v >= (8 if which == 0 else 70):
                    ax.text(l + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if stage != "other" else TEXT, zorder=3)
            left += vals
        for y, tot in zip(ys, left):
            ax.text(tot, y, f"  {tot:.0f}", va="center", fontsize=9, color=TEXT)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(0, left.max() * 1.15)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(ys, [f"{n}\n{'GPU' if n == 'frame bank' else 'Neural Engine'}, "
                            f"{s['fps']:.0f} frames/s" for n, s in zip(names, stats)])
    axes[1].axvline(1000, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    fig.legend(handles=[Patch(color=STAGE_COLORS["encoder"], label="encoder"),
                            Patch(color=STAGE_COLORS["decoder"], label="decoder (+ memory, frame bank)"),
                            Patch(color=STAGE_COLORS["other"], label="other (preprocess, mask, box)")],
               loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Where the time goes on the iPhone 17 Pro", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, -0.03, "30 Hz camera, box prompt. Plain tracker: ANE-safe encoder on the Neural Engine, decoder on "
             "the GPU. Frame bank: every model on the GPU, Release build. First frame (model warm-up) and pauses over "
             "0.3 s left out.\nRight panel adds up time on all chips, so it can pass 1000 ms when the Neural Engine "
             "and GPU work at once. It tracks energy only loosely: chips differ in power.",
             fontsize=8, color=MUTED, va="top")
    fig.tight_layout()
    png = os.path.join(RUNS, "tracker_time_breakdown.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
