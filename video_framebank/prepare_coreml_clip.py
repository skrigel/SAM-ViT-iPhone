"""Extract a reproducible 18-frame smoke-test clip from EdgeTAM's bundled video."""

import argparse
from pathlib import Path

import av


def main():
    root = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video", default=str(root / "third_party/EdgeTAM/examples/23_racecar.mp4")
    )
    parser.add_argument("--out", default=str(root / "out/reference_frames"))
    parser.add_argument("--count", type=int, default=18)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("*.jpg")):
        parser.error("Output already contains JPEG frames; use a new directory")
    count = 0
    with av.open(args.video) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i >= args.count:
                break
            frame.to_image().save(out / f"{i:05d}.jpg")
            count += 1
    if count != args.count:
        raise RuntimeError(f"Only {count} frames available")
    print(f"Extracted {count} frames to {out}")


if __name__ == "__main__":
    main()
