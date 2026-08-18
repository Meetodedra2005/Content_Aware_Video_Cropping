"""
batch.py
--------
Phase 6: render a whole folder of videos in one command.

`render.py` handles one file. Producing a sample set from the datasets means
running it 21 times by hand, watching for failures, and collecting the results
yourself -- which is exactly the kind of thing that gets done once, inconsistently,
and then not repeated.

This wraps it:

  * every video in a folder, rendered with the same settings
  * **one failure does not stop the run** -- a single unreadable file should not
    cost you the other twenty renders
  * a summary table at the end, and a non-zero exit code if anything failed
  * `--skip-existing` so an interrupted run can be resumed rather than restarted

Usage:
    python batch.py ../data/Dataset1 -o ../output/dataset1
    python batch.py ../data/Dataset2 -o ../output/dataset2 --mode cluster
    python batch.py ../data/Dataset1 -o ../output/d1 --max-seconds 15 --skip-existing
"""

from __future__ import annotations
import argparse
import glob
import os
import sys
import time
import traceback
from typing import List, Optional

import config
from render import render

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm")


def find_videos(folder: str) -> List[str]:
    found: List[str] = []
    for ext in VIDEO_EXTENSIONS:
        found.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        found.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    # De-duplicate: on Windows the case-insensitive filesystem returns the same
    # file for both *.mp4 and *.MP4.
    unique = {os.path.realpath(p): p for p in found}
    return sorted(unique.values())


def run_batch(
    input_folder: str,
    output_folder: str,
    max_seconds: Optional[float],
    height: Optional[int],
    crf: Optional[int],
    preset: Optional[str],
    include_audio: bool,
    skip_existing: bool,
    suffix: str,
) -> int:
    videos = find_videos(input_folder)
    if not videos:
        print(f"ERROR: no videos found in {input_folder}")
        print(f"       looked for: {', '.join(VIDEO_EXTENSIONS)}")
        return 1

    os.makedirs(output_folder, exist_ok=True)

    print(f"Batch rendering {len(videos)} video(s)")
    print(f"  from : {input_folder}")
    print(f"  to   : {output_folder}")
    print(f"  mode : {config.CROP_MODE}"
          f"{', zoom on' if config.CROP_ZOOM_ENABLED else ''}")
    if max_seconds:
        print(f"  limit: first {max_seconds:g}s of each")
    print()

    results = []
    batch_started = time.perf_counter()

    for index, video in enumerate(videos, start=1):
        stem = os.path.splitext(os.path.basename(video))[0]
        out_path = os.path.join(output_folder, f"{stem}{suffix}.mp4")

        print("=" * 72)
        print(f"[{index}/{len(videos)}] {os.path.basename(video)}")
        print("=" * 72)

        if skip_existing and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"  already rendered, skipping ({out_path})\n")
            results.append((stem, "skipped", 0.0))
            continue

        started = time.perf_counter()
        try:
            code = render(
                video_path=video,
                output_path=out_path,
                max_seconds=max_seconds,
                height=height,
                crf=crf,
                preset=preset,
                include_audio=include_audio,
                quiet=True,
            )
            status = "ok" if code == 0 else "FAILED"
        except KeyboardInterrupt:
            print("\ninterrupted by user")
            results.append((stem, "interrupted", time.perf_counter() - started))
            break
        except Exception:
            # One bad file must not cost the rest of the batch. The traceback is
            # printed rather than swallowed so the failure is diagnosable.
            print(f"  ERROR while rendering {stem}:")
            print("  " + traceback.format_exc().replace("\n", "\n  ").rstrip())
            status = "ERROR"

        elapsed = time.perf_counter() - started
        results.append((stem, status, elapsed))
        print()

    # -- summary ------------------------------------------------------------
    total_elapsed = time.perf_counter() - batch_started
    print("=" * 72)
    print("BATCH SUMMARY")
    print("=" * 72)
    print(f"{'video':<28} {'status':<12} {'time':>8}")
    for stem, status, elapsed in results:
        shown = stem if len(stem) <= 27 else stem[:24] + "..."
        print(f"{shown:<28} {status:<12} {elapsed:7.1f}s")

    ok = sum(1 for _, s, _ in results if s == "ok")
    skipped = sum(1 for _, s, _ in results if s == "skipped")
    bad = [stem for stem, s, _ in results if s in ("FAILED", "ERROR")]

    print()
    print(f"  rendered : {ok}")
    if skipped:
        print(f"  skipped  : {skipped}")
    if bad:
        print(f"  failed   : {len(bad)} -> {', '.join(bad)}")
    print(f"  total    : {total_elapsed / 60:.1f} min")
    print(f"\nOutput in {output_folder}")

    return 1 if bad else 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Reframe every video in a folder to 9:16 portrait.")
    p.add_argument("folder", help="folder of input videos")
    p.add_argument("-o", "--output", required=True, help="output folder")
    p.add_argument("--mode", choices=["dominant", "cluster"])
    p.add_argument("--zoom", action="store_true")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="render only the first N seconds of each video")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--crf", type=int, default=None)
    p.add_argument("--preset", default=None)
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--skip-existing", action="store_true",
                   help="leave already-rendered outputs alone (resume a run)")
    p.add_argument("--suffix", default="_portrait",
                   help="appended to each output filename (default _portrait)")
    args = p.parse_args()

    if args.mode:
        config.CROP_MODE = args.mode
    if args.zoom:
        config.CROP_ZOOM_ENABLED = True

    if not os.path.isdir(args.folder):
        print(f"ERROR: not a folder: {args.folder}")
        return 1

    if os.path.realpath(args.folder) == os.path.realpath(args.output):
        # Outputs would land beside the inputs and be picked up as inputs on a
        # re-run; worse, a name collision could overwrite a source video.
        print("ERROR: output folder must be different from the input folder.")
        return 1

    return run_batch(
        input_folder=args.folder,
        output_folder=args.output,
        max_seconds=args.max_seconds,
        height=args.height,
        crf=args.crf,
        preset=args.preset,
        include_audio=not args.no_audio,
        skip_existing=args.skip_existing,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    sys.exit(main())
