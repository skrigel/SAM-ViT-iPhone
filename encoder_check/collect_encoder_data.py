"""Export figure-ready CSVs for the encoder figures (plots 1-3) into encoder_check/report_data/.

Three of the four inputs come straight off the phone and are already tidy; this mostly copies and
joins them. The exception is energy: Core ML reports no power, so mJ per encoder pass was derived
by hand from an Instruments Power Profiler trace (whole-phone power above idle x segment duration
/ passes) and until now existed only as prose in phone/plot2_table.md. Keeping it in a markdown
table meant the one number the energy figure is built on could not be plotted without retyping it,
so it is declared here with its provenance attached.

  $PY encoder_check/collect_encoder_data.py

Writes encoder_check/report_data/
  variants.csv      one row per encoder x chip: accuracy, numerical agreement, latency, energy
  objects.csv       one row per variant x DAVIS object: the per-object spread behind the means
  energy_runs.csv   per-segment benchmark log (idle/encoder alternating), for checking the trace
"""

import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PHONE = os.path.join(HERE, "phone")
OUT = os.path.join(HERE, "report_data")

# Energy per encoder pass, from PowerProfiler_26-12-02_154547_to_26-12-02_160031_001.atrc paired with
# energy_benchmark-20261202-154550.csv. Idle baseline 2.48 %/hr (409 mW), battery 16.45 Wh.
#   mJ/pass = (whole-phone power above idle) x (segment duration) / passes
# Two rounds per variant (forward then reverse order), so a variant that ran later on a warmer phone
# is not penalised; both are kept because their spread is the honest error bar.
ENERGY_MJ = {
    "Stock, GPU":              dict(round1=155, round2=133, mean=144),
    "Stock, Neural Engine":    dict(round1=63,  round2=60,  mean=62),
    "ANE-safe, Neural Engine": dict(round1=104, round2=100, mean=102),
    "ANE-safe, GPU":           dict(round1=140, round2=149, mean=145),
}

UNIT_LABEL = {"cpuAndGPU": "GPU", "cpuAndNeuralEngine": "Neural Engine",
              "cpuOnly": "CPU", "all": "all (Core ML picks)", "fp32": "PyTorch FP32"}


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    os.makedirs(OUT, exist_ok=True)

    # -- variants: the table both plot 1 and plot 3 are built from.
    out = []
    for r in rows(os.path.join(PHONE, "encoder_check.csv")):
        if r.get("error"):
            continue
        e = ENERGY_MJ.get(r["variant"], {})
        out.append(dict(
            variant=r["variant"], model=r["model"], units=r["units"],
            chip=UNIT_LABEL.get(r["units"], r["units"]),
            # "ANE-safe" = Em's export with the ExpForm GELU and the LiteMLA K-scale fix.
            fixed=int(r["model"].endswith("ANE")),
            miou_gt=float(r["miou_gt"]),                 # accuracy vs hand-drawn outlines
            agreement_fp32=float(r["agreement_fp32"]),   # mask IoU vs PyTorch FP32 (numerics)
            latency_p50_ms=float(r["encoder_p50_ms"]) if r["encoder_p50_ms"] else "",
            latency_p90_ms=float(r["encoder_p90_ms"]) if r["encoder_p90_ms"] else "",
            load_ms=float(r["load_ms"]) if r["load_ms"] else "",
            energy_mj=e.get("mean", ""), energy_mj_round1=e.get("round1", ""),
            energy_mj_round2=e.get("round2", ""),
            objects=int(r["objects"]), device=r["device"]))
    write(os.path.join(OUT, "variants.csv"), out)

    # -- per-object spread, for showing the distribution behind each mean.
    objs = sorted(glob.glob(os.path.join(PHONE, "encoder_check_objects-*.csv")))
    if objs:
        detail = [dict(variant=r["variant"], video=r["video"], object=int(r["object"]),
                       iou_gt=float(r["iou_gt"]), iou_fp32=float(r["iou_fp32"]))
                  for r in rows(objs[-1])]
        write(os.path.join(OUT, "objects.csv"), detail)

    # -- raw benchmark segments, so the energy derivation can be re-checked against the trace.
    runs = sorted(glob.glob(os.path.join(PHONE, "energy_benchmark-*.csv")))
    if runs:
        write(os.path.join(OUT, "energy_runs.csv"), rows(runs[-1]))


def write(path, data):
    if not data:
        return
    fields = list(dict.fromkeys(k for r in data for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(data)
    print(f"wrote {path}  ({len(data)} rows)")


if __name__ == "__main__":
    main()
