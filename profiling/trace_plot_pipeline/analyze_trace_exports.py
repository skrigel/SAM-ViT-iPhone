#!/usr/bin/env python3
"""Flatten xctrace XML exports and generate high-value profiling plots.
Usage: python3 analyze_trace_exports.py profiling/raw --out profiling/analysis
"""
from pathlib import Path
import argparse, re, xml.etree.ElementTree as ET
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

TIME_KEYS = ('timestamp','event-time','start-time','end-time','start','end','time','duration')
START_KEYS = ('start-time','start','begin-time','begin','interval-start','timestamp')
END_KEYS = ('end-time','end','finish-time','finish','interval-end')


def localtag(el): return el.tag.split('}')[-1]

def flatten_xml(path):
    root=ET.parse(path).getroot()
    # Resolve common xctrace id/ref strings
    refs={}
    for e in root.iter():
        if e.get('id'):
            refs[e.get('id')]=e.get('fmt') or (e.text or '').strip()
    rows=[]
    for row in root.iter():
        if localtag(row) != 'row': continue
        record={}
        for child in row:
            key=localtag(child)
            val=child.get('fmt') or (child.text or '').strip()
            if child.get('ref') in refs: val=refs[child.get('ref')]
            # Include nested fields as dotted names
            for sub in child.iter():
                if sub is child: continue
                skey=f'{key}.{localtag(sub)}'
                sval=sub.get('fmt') or (sub.text or '').strip()
                if sub.get('ref') in refs: sval=refs[sub.get('ref')]
                if sval: record[skey]=sval
            if val: record[key]=val
        if record: rows.append(record)
    return pd.DataFrame(rows)

def parse_time(value):
    if value is None: return None
    s=str(value).strip()
    try:
        v=float(s)
        # xctrace event-time numeric values are commonly nanoseconds.
        # Convert large raw ticks to seconds; ordinary second values remain unchanged.
        return v/1e9 if abs(v)>1e7 else v
    except ValueError: pass
    # xctrace clock strings like 00:01.234.567 (display format); normalize digits
    m=re.match(r'^(?:(\d+):)?(\d+)\.(\d{3})\.(\d{3})$',s)
    if m:
        hh=int(m.group(1) or 0); mm=int(m.group(2)); ms=int(m.group(3)); us=int(m.group(4))
        return hh*3600+mm*60+ms/1000+us/1e6
    return None

def pick_col(df, candidates):
    low={str(c).lower():c for c in df.columns}
    for c in candidates:
        if c in low: return low[c]
    # fuzzy contains match, only if unique
    for c in candidates:
        hits=[orig for k,orig in low.items() if c in k]
        if len(hits)==1: return hits[0]
    return None

def normalize_signposts(df):
    if df.empty: return pd.DataFrame()
    name=pick_col(df,['signpost-name','name'])
    etype=pick_col(df,['event-type'])
    ts=pick_col(df,['event-time','timestamp'])
    proc=pick_col(df,['process'])
    if not all([name,etype,ts]): return pd.DataFrame()
    d=df.copy()
    d['time_sec']=d[ts].map(parse_time)
    d['name_norm']=d[name].astype(str)
    d['event_norm']=d[etype].astype(str).str.lower()
    if proc: d['process_norm']=d[proc].astype(str)
    d=d.dropna(subset=['time_sec']).sort_values('time_sec')
    # Signpost begin/end pair by name (FIFO), optionally thread/process to separate concurrent lanes
    from collections import defaultdict, deque
    starts=defaultdict(deque); intervals=[]
    for _,r in d.iterrows():
        nm=r['name_norm']; ev=r['event_norm']; t=float(r['time_sec'])
        lane=(nm, str(r.get('process_norm','')), str(r.get('Thread','')))
        if 'begin' in ev or ev in ('start','interval begin'):
            starts[lane].append(t)
        elif 'end' in ev or ev in ('finish','interval end'):
            if starts[lane]:
                st=starts[lane].popleft();
                if t>=st: intervals.append({'name':nm,'process':lane[1],'thread':lane[2],'start_s':st,'end_s':t,'duration_ms':(t-st)*1000})
    return pd.DataFrame(intervals)

def plot_stage_latency(intervals,outdir):
    if intervals.empty: return
    stage=intervals[intervals['name'].str.lower().isin(['encode','encoder','decode','decoder','motion'])].copy()
    if stage.empty: return
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(10,5)); order=stage.groupby('name')['duration_ms'].median().sort_values().index
    sns.boxplot(data=stage,x='name',y='duration_ms',order=order,showfliers=False)
    plt.title('Signpost Stage Latency Distribution'); plt.xlabel('Stage'); plt.ylabel('Duration (ms)'); plt.tight_layout(); plt.savefig(outdir/'stage_latency_boxplot.png',dpi=180); plt.close()
    plt.figure(figsize=(12,5)); sns.scatterplot(data=stage,x='start_s',y='duration_ms',hue='name',s=20,alpha=.7)
    plt.title('Stage Latency Over Trace Time'); plt.xlabel('Trace time (s)'); plt.ylabel('Duration (ms)'); plt.tight_layout(); plt.savefig(outdir/'stage_latency_over_time.png',dpi=180); plt.close()
    summary=stage.groupby('name')['duration_ms'].agg(['count','median','mean','std','max']).reset_index(); summary.to_csv(outdir/'stage_latency_summary.csv',index=False)

def plot_interval_activity(intervals, outdir, table_name="activity"):
    """
    Plot interval data from flattened xctrace tables.
    Supports either start/end columns OR start/duration columns.
    """
    if intervals.empty:
        print(f"{table_name}: empty table, skipping")
        return

    d = intervals.copy()

    # Detect start time
    stcol = pick_col(d, START_KEYS)
    if stcol is None:
        print(f"{table_name}: no start-time field, skipping")
        return

    d["start_sec"] = d[stcol].map(parse_time)

    # Detect end time OR calculate end from duration
    endcol = pick_col(d, END_KEYS)
    durcol = pick_col(d, ["duration"])

    if endcol:
        d["end_sec"] = d[endcol].map(parse_time)
    elif durcol:
        d["duration_sec"] = d[durcol].map(parse_time)

        # xctrace durations are usually in seconds
        d["end_sec"] = d["start_sec"] + d["duration_sec"]
    else:
        print(f"{table_name}: no end/duration field, skipping interval plot")
        return

    d = d.dropna(subset=["start_sec", "end_sec"])
    d = d[d["end_sec"] >= d["start_sec"]]

    if d.empty:
        print(f"{table_name}: no valid intervals, skipping")
        return

    # Identify useful labels for the y-axis
    labelcol = pick_col(
        d,
        ["name", "label", "activity", "state", "type", "category",
         "gpu-channel-name", "mps-event-name", "coreml-model-name"]
    )

    d["label"] = d[labelcol].astype(str) if labelcol else table_name

    # Keep timeline readable for very large datasets
    d = d.sort_values("start_sec").tail(4000)

    labels = list(d.groupby("label", sort=False).groups.keys())

    fig, ax = plt.subplots(figsize=(14, max(4, min(10, len(labels) * 0.3))))

    for y, (label, g) in enumerate(d.groupby("label", sort=False)):
        # IMPORTANT: y must be an array matching the x arrays' length
        y_positions = np.full(len(g), y)

        ax.hlines(
            y=y_positions,
            xmin=g["start_sec"].to_numpy(),
            xmax=g["end_sec"].to_numpy(),
            linewidth=2
        )

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Trace time (seconds)")
    ax.set_title(f"{table_name}: Activity Timeline")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(outdir / f"{table_name}_timeline.png", dpi=180)
    plt.close(fig)

    print(f"{table_name}: saved timeline")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('raw_dir',type=Path); ap.add_argument('--out',type=Path,default=Path('profiling/analysis')); args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); tables_dir=args.out/'flattened_tables'; tables_dir.mkdir(exist_ok=True)
    all_tables={}
    for p in sorted(args.raw_dir.glob('*.xml')):
        if p.name.lower()=='toc.xml': continue
        try:
            df=flatten_xml(p)
            if not df.empty:
                df.to_csv(tables_dir/(p.stem+'.csv'),index=False)
                all_tables[p.stem]=df
                print(f'{p.name}: {len(df)} rows, fields={list(df.columns)[:12]}')
            else: print(f'{p.name}: no row records found')
        except Exception as e: print(f'{p.name}: ERROR {e}')
    # Signpost timing plots from the app's own events
    sign=all_tables.get('os-signpost')
    if sign is None: sign=all_tables.get('OSSignpostIntervals')
    intervals=normalize_signposts(sign) if sign is not None else pd.DataFrame()
    if not intervals.empty:
        intervals.to_csv(args.out/'signpost_intervals.csv',index=False)
        plot_stage_latency(intervals,args.out)
        print(f'Paired signpost intervals: {len(intervals)}')
    else: print('Could not automatically pair signposts; inspect flattened os-signpost.csv columns and event names.')
    # Attempt generic interval timelines for accelerator and thermal tables
    for key in [
    'ane-hw-intervals',
    'coreml-os-signpost',
    'mps-hw-intervals',
    'metal-gpu-intervals',
    'metal-gpu-execution-points',
    'device-thermal-state-intervals'
    ]:
        if key in all_tables:
            plot_interval_activity(
                all_tables[key],
                args.out,
                table_name=key)
    print(f'Analysis outputs in: {args.out.resolve()}')

if __name__=='__main__': main()
