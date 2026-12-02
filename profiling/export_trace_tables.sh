
#!/bin/bash
set -euo pipefail

TRACE="${1:?Usage: ./export_trace_tables.sh path/to/trace.trace}"
OUT="profiling/raw"

mkdir -p "$OUT"

# Schema names taken from your actual trace TOC.
SCHEMAS=(
  "os-signpost"
  "OSSignpostIntervals"
  "device-thermal-state-intervals"
  "ane-hw-intervals"
  "coreml-os-signpost"
  "mps-hw-intervals"
  "metal-gpu-intervals"
  "metal-gpu-execution-points"
  "metal-command-buffer-completed"
  "gpu-shader-profiler-sample"
  "metal-shader-profiler-intervals"
  "metal-application-encoders-list"
  "metal-object-label"
  "metal-gpu-state-intervals"
  "graphics-compiler-spill-events"
  "metal-shader-profiler-shader-list"
  "metal-io-surface-access"
  "metal-command-buffer-frame-assignment"
  "metal-gpu-submission-to-command-buffer-id"
  "metal-object-dependency-chain-gpu"
  "gpu-shader-profiler-interval"
  "device-gpu-info"
  "thread-info"
  "process-info"
  "time-info"
  "PointsOfInterestEvents"
  "StateReportingIntervals"
)

echo "Exporting TOC..."
xcrun xctrace export --input "$TRACE" --toc > "$OUT/toc.xml"

for schema in "${SCHEMAS[@]}"; do
    echo "Exporting: $schema"

    xpath="/trace-toc/run[@number='1']/data/table[@schema='$schema']"

    if xcrun xctrace export --input "$TRACE" --xpath "$xpath" \
        --output "$OUT/${schema}.xml" 2>/dev/null; then
        echo "  OK: $OUT/${schema}.xml"
    else
        echo "  SKIP (no exportable data)"
        rm -f "$OUT/${schema}.xml"
    fi
done

echo "Done. Raw exports: $OUT"
