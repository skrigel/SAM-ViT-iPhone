#!/usr/bin/env python3
"""Generate starter profiling CSVs from an xctrace os-signpost XML export.

Usage: python3 generate_profiling_csvs.py signposts.xml --out profiling
Creates profiling/events.csv (normalized signpost events) and profiling/runs.csv (metadata/metrics template).
"""
from pathlib import Path
import argparse
import xml.etree.ElementTree as ET
import pandas as pd


RUN_COLUMNS = [
    "run_id", "config_id", "target_encode_hz", "realized_encode_hz",
    "encoder_p50_ms", "encoder_p90_ms", "decoder_p50_ms", "motion_p50_ms",
    "e2e_p50_ms", "mean_power_mw", "j_and_f", "thermal_start", "thermal_end",
    "motion_source", "resolution", "notes"
]
EVENT_COLUMNS = [
    "timestamp_s", "timestamp_ns", "event_type", "name", "subsystem", "category",
    "signpost_id", "process", "thread", "scope", "format_string", "trace_return_location"
]

def tag(el):
    return el.tag.split("}")[-1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("xml", type=Path, help="xctrace XML export (os-signpost table)")
    parser.add_argument("--out", type=Path, default=Path("profiling"), help="output directory (default: profiling)")
    args = parser.parse_args()
    if not args.xml.exists():
        raise FileNotFoundError(args.xml)
    args.out.mkdir(parents=True, exist_ok=True)

    root = ET.parse(args.xml).getroot()
    node = next((n for n in list(root)
                if n.find("schema") is not None and n.find("schema").get("name") == "os-signpost"), None)
    if node is None:
        raise RuntimeError("XML does not contain an os-signpost table")

    # Resolve xctrace's id/ref shorthand.
    id_map = {}
    for el in node.iter():
        if "id" in el.attrib:
            id_map[el.attrib["id"]] = {"text": (el.text or "").strip(), "fmt": el.attrib.get("fmt")}
    def val(el):
        if el is None: return ""
        if "ref" in el.attrib:
            ref = id_map.get(el.attrib["ref"], {})
            return ref.get("fmt") or ref.get("text") or ""
        return el.attrib.get("fmt") or (el.text or "").strip()

    raw=[]
    for row in node.findall("row"):
        d={tag(c):val(c) for c in row}
        # For timestamp, use raw numeric text (fmt is human-formatted clock time).
        ts=row.find("event-time")
        if ts is not None and (ts.text or "").strip():
            d["event-time"]=(ts.text or "").strip()
        raw.append(d)
    df=pd.DataFrame(raw)
    if df.empty or "event-time" not in df:
        raise RuntimeError("No timestamped signpost rows found")
    df["timestamp_ns"] = pd.to_numeric(df["event-time"], errors="coerce")
    df=df.dropna(subset=["timestamp_ns"]).copy()
    df["timestamp_s"]=(df["timestamp_ns"]-df["timestamp_ns"].min())/1e9
    events=pd.DataFrame({
        "timestamp_s":df["timestamp_s"], "timestamp_ns":df["timestamp_ns"],
        "event_type":df.get("event-type", ""), "name":df.get("signpost-name", ""),
        "subsystem":df.get("subsystem", ""), "category":df.get("category", ""),
        "signpost_id":df.get("os-signpost-identifier", ""), "process":df.get("process", ""),
        "thread":df.get("thread", ""), "scope":df.get("string", ""),
        "format_string":df.get("format-string", ""), "trace_return_location":df.get("return-location", "")
    })
    events=events.reindex(columns=EVENT_COLUMNS)
    event_path=args.out/"events.csv"
    events.to_csv(event_path,index=False)

    runs_path=args.out/"runs.csv"
    if not runs_path.exists():
        pd.DataFrame(columns=RUN_COLUMNS).to_csv(runs_path,index=False)
    else:
        # preserve existing entries, but make sure all required columns are present
        existing=pd.read_csv(runs_path)
        for c in RUN_COLUMNS:
            if c not in existing.columns: existing[c]=""
        existing[RUN_COLUMNS].to_csv(runs_path,index=False)

    # Report how many app-owned events were actually found; this helps detect missing signposts.
    app_mask=events["subsystem"].astype(str).str.contains("iPhone-SAM-ViT",case=False,na=False) | events["category"].astype(str).eq("frames")
    print(f"Wrote {event_path} ({len(events):,} rows)")
    print(f"Wrote/updated {runs_path} (blank metrics are intentionally not fabricated)")
    print(f"App-specific rows detected: {int(app_mask.sum())}")
    if int(app_mask.sum()) < 10:
        print("WARNING: very few app-specific signposts in this trace. Check the recording configuration and app's signpost emission before using this for analysis.")

if __name__ == "__main__":
    main()
