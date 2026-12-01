# EfficientViT-SAM trace analysis pipeline

This pipeline converts your **existing xctrace XML exports** into flattened CSVs and a few high-value Seaborn plots. It does not pretend that accelerator activity intervals equal utilization percentages or power.

## High-value plots (initial set)

1. **Encode/decode/motion latency distribution** (`stage_latency_boxplot.png`) — compares latency variability and tails across stages.
2. **Stage latency over trace time** (`stage_latency_over_time.png`) — helps spot latency drift over the 90-second capture.
3. **Generic interval timeline** (`generic_interval_timeline.png`) — attempts a timeline for tables with recognizable start/end columns. Treat it as exploratory; field mappings are heuristic.
4. **Stage latency summary CSV** — count, median, mean, standard deviation, maximum for paired signposts.
5. **Flattened raw tables** — every export with XML rows becomes a CSV in `flattened_tables/`, preserving field names as much as possible for inspection/re-mapping.

## Step-by-step

### 1. Export the trace tables
Run the previously created `export_trace_tables.sh` from your project root:

```bash
./export_trace_tables.sh profiling/traces/sweep.trace
```
The exports should be under `profiling/raw/`. Check that `toc.xml` and table XMLs exist.

### 2. Install dependencies

```bash
python3 -m pip install pandas matplotlib seaborn
```

### 3. Copy the analysis script into your project
Place `analyze_trace_exports.py` in the project root or any convenient location.

### 4. Run it

```bash
python3 analyze_trace_exports.py profiling/raw --out profiling/analysis
```

### 5. Review output

```text
profiling/analysis/
├── flattened_tables/          # flattened CSV for each exported XML table
├── signpost_intervals.csv    # paired app intervals (if pairing succeeds)
├── stage_latency_summary.csv # stats for encode/decode/motion (if found)
├── stage_latency_boxplot.png
├── stage_latency_over_time.png
└── generic_interval_timeline.png (if fields can be identified)
```

## What this first pass can and cannot tell you

- **Can:** your own stage latency distributions; run-time drift; when exported ANE/GPU/Core ML activity intervals occur; thermal interval transitions if the export has usable fields.
- **Cannot infer from these tables alone:** exact CPU/GPU/ANE utilization percentages, watts/mW, energy, or accelerator attribution to a specific app stage. Hardware active periods are not utilization.
- The interval-timeline code uses candidate field-name heuristics. Apple's export layouts differ; if a hardware table does not produce a plot, use the generated flattened CSV and printed column names to tailor that table's parser.

## Best next plots once fields are confirmed

- Overlay app encode/decode/motion intervals and ANE/Core ML/GPU active periods on one shared timeline.
- Encoder latency rolling median (window ~25–50 frames) vs elapsed trace time.
- Thermal-state step timeline aligned with latency.
- Encode frequency realized from timestamps vs requested target.

For an accurate combined timeline, we need verify that each export's time values are in the same trace-relative clock and identify the exact start/end fields. Do not combine raw timestamps until this is confirmed.
