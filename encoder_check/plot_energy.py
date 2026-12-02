"""Plot 2 (energy per encoder pass vs segmentation accuracy) from a Power Profiler trace of the app's energy benchmark.

Inputs, all from the phone:
  - a Power Profiler trace (.atrc from Settings -> Developer -> Performance Trace, or a .trace from Instruments),
    recorded on battery while Params -> Energy benchmark ran;
  - Documents/energy_benchmark-<stamp>.csv: each segment's wall-clock start/end and, for encoder segments, the
    number of passes (EnergyBenchmark.swift);
  - Documents/encoder_check.csv: accuracy per encoder / chip (EncoderCheck.swift).

Method. Power Profiler's only absolute lane is whole-phone power, as % of battery per hour, about once a second.
For every encoder segment: mean power over the segment (first 3 s and last 1 s dropped) minus the idle baseline
(median over the idle segments, first 10 s of each dropped so the tail of the previous run is excluded) is the power
the encoder adds; times the segment's length and divided by its passes, the energy one pass adds. Both rounds
(forward and reverse order) are averaged; the error bars span them. Converting % of battery to joules needs the
battery's energy (--battery_wh); ratios between encoders do not depend on it.

  PY=../efficientvit/.venv/bin/python
  $PY encoder_check/plot_energy.py --trace ~/Downloads/PowerProfiler_....atrc --device <UDID>     # pulls both CSVs
  $PY encoder_check/plot_energy.py --trace ... --bench encoder_check/phone/energy_benchmark-....csv \\
      --accuracy encoder_check/phone/encoder_check.csv
Writes encoder_check/phone/plot2_energy_accuracy.png and plot2_table.md.
"""

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_encoder_check import CHIP, MODEL_NAMES, MUTED, TEXT, GRID, bundle_id, pull  # noqa: E402

# iPhone 17 Pro, eSIM-only (US): 4,252 mAh (Apple's EU energy label) x ~3.87 V nominal.
BATTERY_WH = {"iPhone18,1": 16.45}
VERSION = {"Stock": "stock", "ANE-safe": "GELU + LiteMLA fix"}


def xctrace_table(trace, schema, out_dir):
    path = os.path.join(out_dir, schema + ".xml")
    subprocess.run(["xcrun", "xctrace", "export", "--input", trace, "--xpath",
                    f"/trace-toc/run[@number='1']/data/table[@schema='{schema}']", "--output", path],
                   check=True, capture_output=True)
    return path


def table_rows(path):
    """xctrace export XML -> list of {mnemonic: text}; resolves its id/ref de-duplication."""
    node = ET.parse(path).getroot().find("node")
    cols = [c.find("mnemonic").text for c in node.find("schema").findall("col")]
    ids, out = {}, []
    for row in node.findall("row"):
        vals = []
        for el in row:
            if "ref" in el.attrib:
                el = ids[el.attrib["ref"]]
            for sub in el.iter():
                if "id" in sub.attrib:
                    ids.setdefault(sub.attrib["id"], sub)
            vals.append(el.text)
        out.append(dict(zip(cols, vals)))
    return out


def trace_start(trace):
    toc = subprocess.run(["xcrun", "xctrace", "export", "--input", trace, "--toc"], check=True,
                         capture_output=True, text=True).stdout
    return dt.datetime.fromisoformat(re.search(r"<start-date>([^<]+)</start-date>", toc).group(1))


def mean_power(t, d, p, a, b):
    """Time-weighted mean of the 1 s power samples over [a, b] (trace seconds)."""
    w = np.clip(np.minimum(t + d, b) - np.maximum(t, a), 0, None)
    return float((w * p).sum() / w.sum()) if w.sum() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="Power Profiler .atrc or .trace")
    ap.add_argument("--bench", help="energy_benchmark-<stamp>.csv (default: newest on the phone, with --device)")
    ap.add_argument("--accuracy", help="encoder_check.csv (default: encoder_check/phone/, or pulled with --device)")
    ap.add_argument("--device", help="iPhone name or UDID, to copy the CSVs off the phone")
    ap.add_argument("--battery_wh", type=float, help="battery energy in Wh (default: per device model)")
    ap.add_argument("--all", action="store_true", help="also plot the fixed encoder on the GPU")
    args = ap.parse_args()
    out = os.path.join(HERE, "phone")
    os.makedirs(out, exist_ok=True)

    if args.device:
        bundle = bundle_id()
        if not args.bench:
            ls = subprocess.run(["xcrun", "devicectl", "device", "info", "files", "--device", args.device,
                                 "--domain-type", "appDataContainer", "--domain-identifier", bundle,
                                 "--subdirectory", "Documents"], capture_output=True, text=True).stdout
            names = sorted(set(re.findall(r"energy_benchmark-[0-9-]+\.csv", ls)))
            if not names:
                sys.exit("No energy_benchmark-*.csv on the phone: run Params -> Energy benchmark first.")
            args.bench = pull(args.device, bundle, names[-1], out)
        if not args.accuracy:
            args.accuracy = pull(args.device, bundle, "encoder_check.csv", out)
    args.accuracy = args.accuracy or os.path.join(out, "encoder_check.csv")
    if not args.bench:
        sys.exit("Pass --bench, or --device to copy it from the phone.")

    segs = list(csv.DictReader(open(args.bench, newline="")))
    device = segs[0]["device"]
    wh = args.battery_wh or BATTERY_WH.get(device)
    if not wh:
        sys.exit(f"Unknown battery capacity for {device}: pass --battery_wh.")

    # Whole-phone power from the trace, on the trace's clock; segments move onto it via wall-clock time.
    with tempfile.TemporaryDirectory() as tmp:
        rows = table_rows(xctrace_table(args.trace, "SystemPowerLevel", tmp))
        charging = table_rows(xctrace_table(args.trace, "DeviceChargingState", tmp))
    t = np.array([int(r["start"]) / 1e9 for r in rows])
    d = np.array([int(r["duration"]) / 1e9 for r in rows])
    p = np.array([float(r["power-usage"]) for r in rows])            # % of battery per hour
    t0 = trace_start(args.trace)
    for s in segs:
        s["a"] = (dt.datetime.fromisoformat(s["start"].replace("Z", "+00:00")) - t0).total_seconds()
        s["b"] = (dt.datetime.fromisoformat(s["end"].replace("Z", "+00:00")) - t0).total_seconds()
    if min(s["a"] for s in segs) < 0 or max(s["b"] for s in segs) > t[-1] + d[-1]:
        sys.exit("The benchmark is not inside the trace: is this the trace recorded during that run?")

    idle = [mean_power(t, d, p, s["a"] + 10, s["b"] - 1) for s in segs if s["kind"] == "idle"]
    base = float(np.median(idle))

    # Energy per pass per encoder segment.
    per = {}
    for s in segs:
        if s["kind"] != "encoder":
            continue
        pw = mean_power(t, d, p, s["a"] + 3, s["b"] - 1)
        watts = (pw - base) / 100 * wh                                # added power, W
        secs, passes = float(s["seconds"]), int(s["passes"])
        per.setdefault(s["variant"], []).append(dict(
            round=int(s["round"]), pct=pw, watts=watts, mj=1000 * watts * secs / passes, ms=float(s["mean_ms"]),
            rate=passes / secs, units=s["units"]))

    acc = {}
    if os.path.exists(args.accuracy):
        rows = list(csv.DictReader(open(args.accuracy, newline="")))
        rows = [r for r in rows if r["device"] == device] or rows
        stamp = max(r["timestamp"] for r in rows)
        acc = {r["variant"]: r for r in rows if r["timestamp"] == stamp}
    ref = next((r for r in acc.values() if r["units"] == "fp32"), None)

    # Table.
    name = MODEL_NAMES.get(device, device)
    md = [f"# Energy per encoder pass on {name}", "",
          f"Trace {os.path.basename(args.trace)}; benchmark {os.path.basename(args.bench)}. Idle baseline "
          f"{base:.2f} %/hr ({base / 100 * wh * 1000:.0f} mW); battery {wh} Wh. Energy = whole-phone power above idle "
          "x time / passes, so it includes the CPU and memory work of each pass, not only the chip.", "",
          "| Encoder, chip | rounds | power %/hr | added W | passes/s | mean ms | mJ per pass | mIoU |",
          "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for v, rs in per.items():
        mj = [r["mj"] for r in rs]
        summary[v] = dict(mj=float(np.mean(mj)), lo=min(mj), hi=max(mj), units=rs[0]["units"],
                          ms=float(np.mean([r["ms"] for r in rs])),
                          miou=float(acc[v]["miou_gt"]) if v in acc and acc[v]["miou_gt"] else float("nan"))
        md.append(f"| {v} | {len(rs)} | " + " / ".join(f"{r['pct']:.1f}" for r in rs) + " | "
                  + " / ".join(f"{r['watts']:.2f}" for r in rs) + " | "
                  + " / ".join(f"{r['rate']:.0f}" for r in rs) + f" | {summary[v]['ms']:.1f} | "
                  + " / ".join(f"{m:.0f}" for m in mj) + f" (mean {summary[v]['mj']:.0f}) | "
                  + f"{summary[v]['miou']:.1f} |")
    gpu, fixed = summary.get("Stock, GPU"), summary.get("ANE-safe, Neural Engine")
    headline = ""
    if gpu and fixed:
        ratio = gpu["mj"] / fixed["mj"]
        headline = (f"The corrected Neural Engine encoder uses {ratio:.1f}x less energy per pass than the stock GPU "
                    f"encoder ({fixed['mj']:.0f} vs {gpu['mj']:.0f} mJ, {100 * (1 - 1 / ratio):.0f}% less), "
                    f"at {fixed['miou']:.1f} vs {gpu['miou']:.1f} mIoU.")
        md += ["", headline]
    if any(r.get("connected") == "1" or "Charging" in str(r) for r in charging):
        md += ["", "WARNING: the trace reports the phone as charging; system power is then unreliable."]
    open(os.path.join(out, "plot2_table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # Plot: energy across, accuracy up, one point per encoder / chip; error bars span the two rounds.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID})
    shown = ["Stock, GPU", "Stock, Neural Engine", "ANE-safe, Neural Engine"] + (["ANE-safe, GPU"] if args.all else [])
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    if ref:
        ax.axhline(float(ref["miou_gt"]), color=TEXT, linestyle="--", linewidth=1, zorder=1)
        ax.text(0.995, float(ref["miou_gt"]) + 1, f"PyTorch FP32 {float(ref['miou_gt']):.1f}", ha="right",
                va="bottom", fontsize=9, color=TEXT, transform=ax.get_yaxis_transform())
    for v in shown:
        s = summary.get(v)
        if not s or np.isnan(s["miou"]):
            continue
        version, chip = v.split(", ", 1)
        color = CHIP.get(s["units"], ("", MUTED))[1]
        marker = "o" if version == "Stock" else "D"
        ax.errorbar(s["mj"], s["miou"], xerr=[[s["mj"] - s["lo"]], [s["hi"] - s["mj"]]], fmt="none",
                    ecolor=color, elinewidth=2, capsize=0, zorder=2)
        ax.scatter(s["mj"], s["miou"], s=110, color=color, marker=marker, edgecolors="white", linewidths=2,
                   zorder=3)
        ax.annotate(f"{chip}, {VERSION.get(version, version)}\n{s['mj']:.0f} mJ, {s['ms']:.1f} ms/pass",
                    (s["mj"], s["miou"]), xytext=(10, -4 if s["miou"] > 50 else 8), textcoords="offset points",
                    fontsize=9, color=TEXT, va="top" if s["miou"] > 50 else "bottom")
    xs = [summary[v]["hi"] for v in shown if v in summary]
    ax.set_xlim(0, max(xs) * 1.45)
    ax.set_ylim(0, 85)
    ax.set_xlabel("energy per encoder pass (mJ, whole phone above idle)")
    ax.set_ylabel("segmentation accuracy, mIoU vs ground truth (%)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    used = [u for u in CHIP if any(summary.get(v, {}).get("units") == u for v in shown)]
    handles = [Line2D([], [], marker="s", linestyle="", color=CHIP[u][1], markersize=9, label=CHIP[u][0]) for u in used]
    handles += [Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=8, label="stock encoder"),
                Line2D([], [], marker="D", linestyle="", color=MUTED, markersize=8, label="GELU + LiteMLA fix")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    fig.suptitle(f"Encoder: energy per pass vs accuracy ({name})", x=0.01, ha="left", fontsize=13)
    if gpu and fixed:
        ax.set_title(f"Corrected Neural Engine encoder: {fixed['mj']:.0f} mJ per pass, against {gpu['mj']:.0f} mJ for the "
                     f"stock GPU encoder ({gpu['mj'] / fixed['mj']:.1f}x less)\nand more accurate "
                     f"({fixed['miou']:.1f} vs {gpu['miou']:.1f} mIoU). The stock Neural Engine is cheapest but broken.",
                     loc="left", fontsize=9, color=MUTED)
    fig.text(0.01, -0.03, "Energy: Power Profiler whole-phone power above idle x time / passes, 60 s flat out per "
             "encoder, twice (forward and reverse order); bars span the two runs.\nAccuracy: Params -> Encoder "
             "accuracy check (61 DAVIS objects, box prompts).", fontsize=8, color=MUTED, va="top")
    png = os.path.join(out, "plot2_energy_accuracy.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"\nwrote {png}")


if __name__ == "__main__":
    main()
