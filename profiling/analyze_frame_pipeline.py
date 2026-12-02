#!/usr/bin/env python3
"""
Frame-level pipeline analysis for EfficientViT-SAM profiling.

Parses signpost intervals and links them into per-frame records to answer:
- What is the encode latency distribution?
- How much time passes between encodes?
- When is motion prediction used vs full encoding?
- What is the cost of using cached masks vs re-encoding?

Outputs:
- frame_records.csv: per-frame breakdown with encode/decode/motion times
- encode_gaps.csv: time between consecutive encodes
- summary statistics
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def parse_signpost_intervals(csv_path: Path) -> pd.DataFrame:
    """Load and normalize signpost intervals."""
    df = pd.read_csv(csv_path)

    # Filter to pipeline stages
    stages = ['encode', 'encoder', 'decode', 'decoder', 'motion']
    df = df[df['name'].isin(stages)].copy()

    # Normalize to relative time
    min_t = df['start_s'].min()
    df['start_rel'] = df['start_s'] - min_t
    df['end_rel'] = df['end_s'] - min_t

    # Sort by start time
    df = df.sort_values('start_rel').reset_index(drop=True)

    return df


def detect_and_fix_gaps(df: pd.DataFrame, max_gap_s: float = 1.0) -> pd.DataFrame:
    """
    Detect large timestamp gaps (likely trace artifacts) and compress them.
    Returns dataframe with adjusted timestamps.
    """
    df = df.copy()

    # Compute gaps between consecutive events
    df['gap_before'] = df['start_rel'].diff().fillna(0)

    # Find large gaps
    large_gaps = df[df['gap_before'] > max_gap_s].copy()
    if len(large_gaps) > 0:
        print(f"Detected {len(large_gaps)} gaps > {max_gap_s}s:")
        for _, row in large_gaps.iterrows():
            print(f"  Gap of {row['gap_before']:.2f}s at event {row.name}")

    # Compress gaps: subtract cumulative excess gap time
    cumulative_excess = 0.0
    adjustments = []
    for idx, row in df.iterrows():
        if row['gap_before'] > max_gap_s:
            cumulative_excess += row['gap_before'] - max_gap_s
        adjustments.append(cumulative_excess)

    df['time_adjustment'] = adjustments
    df['start_adj'] = df['start_rel'] - df['time_adjustment']
    df['end_adj'] = df['end_rel'] - df['time_adjustment']

    return df


def link_frames(df: pd.DataFrame) -> pd.DataFrame:
    """
    Link signposts into frame records.

    Frame structure observed:
    - decode/decoder: mask decoding (uses previous encode or motion prediction)
    - motion: motion prediction/update (very fast, may be just a marker)
    - encode/encoder: full image encoding (expensive)

    A "frame" here is defined by each decode event.
    We link each decode to its preceding encode and any motion events.
    """
    frames = []

    # Get separate dataframes for each stage
    decodes = df[df['name'] == 'decode'].copy()
    encodes = df[df['name'] == 'encode'].copy()
    motions = df[df['name'] == 'motion'].copy()

    # For each decode, find the most recent encode
    encode_times = encodes['start_adj'].values
    encode_durations = encodes['duration_ms'].values
    encode_ends = encodes['end_adj'].values

    for idx, dec in decodes.iterrows():
        frame = {
            'frame_idx': len(frames),
            'decode_start': dec['start_adj'],
            'decode_end': dec['end_adj'],
            'decode_ms': dec['duration_ms'],
        }

        # Find most recent encode that ended before this decode started
        prior_encodes = encode_ends < dec['start_adj']
        if prior_encodes.any():
            last_enc_idx = np.where(prior_encodes)[0][-1]
            frame['last_encode_end'] = encode_ends[last_enc_idx]
            frame['last_encode_ms'] = encode_durations[last_enc_idx]
            frame['time_since_encode'] = dec['start_adj'] - encode_ends[last_enc_idx]
        else:
            frame['last_encode_end'] = np.nan
            frame['last_encode_ms'] = np.nan
            frame['time_since_encode'] = np.nan

        # Find motion events between last encode and this decode
        if not np.isnan(frame.get('last_encode_end', np.nan)):
            motion_mask = (motions['start_adj'] > frame['last_encode_end']) & \
                         (motions['start_adj'] < dec['start_adj'])
            frame['motion_count'] = motion_mask.sum()
            if motion_mask.any():
                frame['motion_total_ms'] = motions.loc[motion_mask, 'duration_ms'].sum()
            else:
                frame['motion_total_ms'] = 0.0
        else:
            frame['motion_count'] = 0
            frame['motion_total_ms'] = 0.0

        # Was an encode triggered for this frame?
        # Check if there's an encode that starts during/after this decode
        enc_after = (encodes['start_adj'] >= dec['start_adj']) & \
                   (encodes['start_adj'] < dec['start_adj'] + 0.5)  # within 500ms
        frame['triggered_encode'] = enc_after.any()

        frames.append(frame)

    return pd.DataFrame(frames)


def compute_encode_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Compute time between consecutive encodes."""
    encodes = df[df['name'] == 'encode'].copy()
    encodes = encodes.sort_values('start_adj')

    gaps = []
    prev_end = None
    for idx, enc in encodes.iterrows():
        if prev_end is not None:
            gaps.append({
                'encode_idx': len(gaps),
                'gap_ms': (enc['start_adj'] - prev_end) * 1000,
                'encode_start': enc['start_adj'],
                'encode_ms': enc['duration_ms'],
            })
        prev_end = enc['end_adj']

    return pd.DataFrame(gaps)


def compute_summary(frames: pd.DataFrame, encode_gaps: pd.DataFrame) -> dict:
    """Compute summary statistics."""
    summary = {
        'total_frames': len(frames),
        'frames_with_encode': frames['triggered_encode'].sum(),
        'encode_rate': frames['triggered_encode'].mean(),
    }

    # Decode latency
    summary['decode_p50_ms'] = frames['decode_ms'].median()
    summary['decode_p90_ms'] = frames['decode_ms'].quantile(0.90)
    summary['decode_p99_ms'] = frames['decode_ms'].quantile(0.99)

    # Encode latency
    encode_frames = frames[frames['last_encode_ms'].notna()]
    if len(encode_frames) > 0:
        summary['encode_p50_ms'] = encode_frames['last_encode_ms'].median()
        summary['encode_p90_ms'] = encode_frames['last_encode_ms'].quantile(0.90)
        summary['encode_p99_ms'] = encode_frames['last_encode_ms'].quantile(0.99)

    # Encode gaps
    if len(encode_gaps) > 0:
        summary['encode_gap_p50_ms'] = encode_gaps['gap_ms'].median()
        summary['encode_gap_p90_ms'] = encode_gaps['gap_ms'].quantile(0.90)
        summary['encode_gap_mean_ms'] = encode_gaps['gap_ms'].mean()

    # Time since last encode when decode happens
    valid_frames = frames[frames['time_since_encode'].notna()]
    if len(valid_frames) > 0:
        summary['time_since_encode_p50_ms'] = valid_frames['time_since_encode'].median() * 1000
        summary['time_since_encode_p90_ms'] = valid_frames['time_since_encode'].quantile(0.90) * 1000

    return summary


def main():
    parser = argparse.ArgumentParser(description='Frame-level pipeline analysis')
    parser.add_argument('input', type=Path,
                       help='Path to signpost_intervals.csv')
    parser.add_argument('--out', type=Path, default=Path('profiling/analysis'),
                       help='Output directory')
    parser.add_argument('--max-gap', type=float, default=1.0,
                       help='Max gap (seconds) before compression')
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.input}...")
    df = parse_signpost_intervals(args.input)
    print(f"Loaded {len(df)} signpost intervals")

    print(f"\nFixing timestamp gaps (max={args.max_gap}s)...")
    df = detect_and_fix_gaps(df, args.max_gap)

    adjusted_duration = df['end_adj'].max() - df['start_adj'].min()
    print(f"Adjusted trace duration: {adjusted_duration:.2f}s")

    print("\nLinking frames...")
    frames = link_frames(df)
    print(f"Linked {len(frames)} frames")

    print("\nComputing encode gaps...")
    encode_gaps = compute_encode_gaps(df)
    print(f"Found {len(encode_gaps)} encode gaps")

    print("\nSummary:")
    summary = compute_summary(frames, encode_gaps)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")

    # Save outputs
    frames.to_csv(args.out / 'frame_records.csv', index=False)
    encode_gaps.to_csv(args.out / 'encode_gaps.csv', index=False)
    df.to_csv(args.out / 'signpost_intervals_adjusted.csv', index=False)

    # Save summary
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(args.out / 'pipeline_summary.csv', index=False)

    print(f"\nOutputs saved to {args.out}/")


if __name__ == '__main__':
    main()
