"""
calibrate.py - CLI entry point for the two calibration checks that must
pass before trusting any real sprint data (project plan §4):

  fps     verify capture frame rate (metadata + optional tick-frame cross-check)
  scale   compute meters-per-pixel from two calibration pixel coordinates

Find frame numbers and pixel coordinates first with frame_picker.py.

Examples:
    python calibrate.py fps stopwatch.mp4 --tick-frame-a 118 --tick-frame-b 358 --seconds-apart 1.0 --save
    python calibrate.py scale track.mp4 --start-x 132 --finish-x 1487 --distance-m 30.0 --save
"""

from __future__ import annotations

import argparse
from pathlib import Path

from impl.calibration import compute_scale, save_calibration, verify_fps


def cmd_fps(args: argparse.Namespace) -> None:
    result = verify_fps(
        args.video,
        expected_fps=args.expected_fps,
        tolerance=args.tolerance,
        frame_a=args.tick_frame_a,
        frame_b=args.tick_frame_b,
        seconds_apart=args.seconds_apart,
    )
    print(result)
    if args.save:
        save_calibration(args.video, fps_check=result)


def cmd_scale(args: argparse.Namespace) -> None:
    result = compute_scale(args.start_x, args.finish_x, args.distance_m)
    print(result)
    if args.save:
        save_calibration(args.video, scale_check=result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fps_p = sub.add_parser("fps", help="Verify capture frame rate.")
    fps_p.add_argument("video", type=Path)
    fps_p.add_argument("--expected-fps", type=float, default=240.0)
    fps_p.add_argument("--tolerance", type=float, default=5.0)
    fps_p.add_argument("--tick-frame-a", type=int, default=None, help="Frame number of the first tick.")
    fps_p.add_argument("--tick-frame-b", type=int, default=None, help="Frame number of the second tick.")
    fps_p.add_argument("--seconds-apart", type=float, default=None, help="Real time between the two ticks.")
    fps_p.add_argument("--save", action="store_true", help="Write/update the session's calibration JSON.")
    fps_p.set_defaults(func=cmd_fps)

    scale_p = sub.add_parser("scale", help="Compute meters-per-pixel.")
    scale_p.add_argument("video", type=Path)
    scale_p.add_argument("--start-x", type=int, required=True, help="Pixel x-coordinate of the start line.")
    scale_p.add_argument("--finish-x", type=int, required=True, help="Pixel x-coordinate of the finish line.")
    scale_p.add_argument("--distance-m", type=float, required=True, help="Known real-world distance, in meters.")
    scale_p.add_argument("--save", action="store_true", help="Write/update the session's calibration JSON.")
    scale_p.set_defaults(func=cmd_scale)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
