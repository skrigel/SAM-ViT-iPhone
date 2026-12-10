"""Consolidate eval_davis.py result directories into two tidy CSVs for plotting.

eval_davis writes one directory per run with the config encoded in a slash-separated string
("old+motion+reid/sa1-4/argmax/m0.02/tau0.8/legacy/thermal"). That is readable but not plottable:
every figure would start by re-parsing it. This splits the string into columns once.

  $PY video_eval/collect_results.py --tags rebaseline_legacy,toggles_full_sev3,toggles_full_sev5

Writes video_eval/results/report_data/
  per_object.csv   one row per (run, config, video, object) -- for distributions and per-sequence tables
  per_config.csv   one row per (run, config)                -- aggregated the way DAVIS reports it

Aggregation note: J&F is the mean over objects (DAVIS convention), *not* the mean over frames, so
a long video does not outweigh a short one. encodes/frames/dropped are summed, because realized
stride is a rate over the whole run.
"""

import argparse
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

LEG_NAMES = ("thermal", "budget", "drops")
SIGNAL_NAMES = ("box", "imu", "vision")


def parse_config(config):
    """'old+motion+reid/sa1-4/argmax/m0.02/tau0.8/sliding/a0.5/thermal+budget' -> columns.

    Everything after the tracker is optional and order-dependent, which is why this parses by
    recognising each piece rather than by position."""
    parts = config.split("/")
    out = dict(tracker=parts[0], stride="", select="", margin="", reid_tau="",
               loop="", alpha="", signals="", legs="none", motion_floor="", iou_floor="",
               motion_still="", motion_fast="")
    for p in parts[1:]:
        if re.fullmatch(r"s\d+", p):
            out["stride"] = p[1:]
        elif re.fullmatch(r"sa\d+-\d+", p):
            out["stride"] = p[1:]
        elif p in ("argmax", "mask0"):
            out["select"] = p
        elif p.startswith("m") and re.fullmatch(r"m[\d.]+", p):
            out["margin"] = p[1:]
        elif p.startswith("tau"):
            out["reid_tau"] = p[3:]
        elif p in ("legacy", "sliding"):
            out["loop"] = p
        elif p.startswith("a") and re.fullmatch(r"a[\d.]+", p):
            out["alpha"] = p[1:]
        elif p.startswith("mf"):
            out["motion_floor"] = p[2:]
        elif p.startswith("qf"):
            out["iou_floor"] = p[2:]
        elif p.startswith("ms"):
            lo, hi = p[2:].split("-")
            out["motion_still"], out["motion_fast"] = lo, hi
        elif all(n in SIGNAL_NAMES for n in p.split("+")):
            out["signals"] = p
        elif all(n in LEG_NAMES for n in p.split("+")):
            out["legs"] = p
    # Convenience booleans, so a plot can facet on one leg without string matching.
    on = set(out["legs"].split("+")) if out["legs"] != "none" else set()
    for n in LEG_NAMES:
        out[f"leg_{n}"] = int(n in on)
    out["n_legs"] = len(on)
    for n in SIGNAL_NAMES:
        out[f"signal_{n}"] = int(n in out["signals"].split("+"))
    return out


def run_meta(tag):
    """Degradation and latency settings, so severity is a column rather than buried in the tag."""
    path = os.path.join(RESULTS, tag, "summary.json")
    if not os.path.exists(path):
        return {}
    args = json.load(open(path)).get("args", {})
    degrade = args.get("degrade", "") or ""
    # Peak multiplier in the schedule: the severity the run is actually testing.
    peaks = [float(x.split(":")[1]) for x in degrade.split(",") if ":" in x]
    return dict(degrade=degrade, severity=max(peaks) if peaks else 1.0,
                fps=args.get("fps", 0), enc_ms=args.get("enc_ms", 0), dec_ms=args.get("dec_ms", 0),
                camera_hz=args.get("camera_hz", 24), encoder=os.path.basename(args.get("encoder", "")),
                encoder_unit=args.get("encoder_unit", ""), decoder_unit=args.get("decoder_unit", ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", required=True, help="comma-separated result directory names")
    ap.add_argument("--out", default=os.path.join(RESULTS, "report_data"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    per_object, per_config = [], []

    for tag in args.tags.split(","):
        tag = tag.strip()
        path = os.path.join(RESULTS, tag, "per_object.csv")
        if not os.path.exists(path):
            print(f"  skip {tag}: no per_object.csv")
            continue
        meta = run_meta(tag)
        rows = list(csv.DictReader(open(path)))
        for r in rows:
            per_object.append(dict(run=tag, **meta, **parse_config(r["config"]),
                                   config=r["config"], video=r["video"], object=int(r["object"]),
                                   frames=int(r["frames"]), J=float(r["J"]), F=float(r["F"]),
                                   JF=float(r["JF"]), fail=float(r["fail"]),
                                   encodes=int(r["encodes"]), dropped=int(r.get("dropped", 0) or 0)))

        by_config = {}
        for r in rows:
            by_config.setdefault(r["config"], []).append(r)
        for config, rs in by_config.items():
            n = len(rs)
            frames = sum(int(x["frames"]) for x in rs)
            encodes = sum(int(x["encodes"]) for x in rs)
            dropped = sum(int(x.get("dropped", 0) or 0) for x in rs)
            per_config.append(dict(
                run=tag, **meta, **parse_config(config), config=config, objects=n,
                JF=100 * sum(float(x["JF"]) for x in rs) / n,
                J=100 * sum(float(x["J"]) for x in rs) / n,
                F=100 * sum(float(x["F"]) for x in rs) / n,
                fail=100 * sum(float(x["fail"]) for x in rs) / n,
                frames=frames, encodes=encodes, dropped=dropped,
                realized_stride=frames / max(encodes, 1),
                encodes_per_frame=encodes / max(frames, 1),
                drop_rate=dropped / max(frames, 1)))
        print(f"  {tag}: {len(rows)} object-runs, {len(by_config)} configs")

    for name, rows in (("per_object.csv", per_object), ("per_config.csv", per_config)):
        if not rows:
            continue
        # Union of keys: runs from different sweeps carry different policy columns.
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {os.path.join(args.out, name)}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
