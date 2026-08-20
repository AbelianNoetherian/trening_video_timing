"""
calibration.py - Pure logic for the two independent checks that must pass
before trusting any real sprint data (project plan §4):

  1. Frame rate: the video container's own metadata fps vs. an independent
     cross-check by counting frames between two known-duration reference
     points (e.g. whole-second ticks on a filmed stopwatch). Phones can
     silently drop capture rate in low light without the metadata changing,
     so the cross-check is the one that actually catches that failure.

  2. Scale: meters-per-pixel, computed from two calibration pixel
     x-coordinates and the known real-world distance between them. Valid
     across the whole frame for this filming setup (camera perpendicular
     to the midpoint of a straight track, see project plan §7).

Use frame_picker.py to find frame numbers and pixel coordinates by eye,
then feed them into these functions via calibrate.py.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("calibration")


@dataclass
class FpsCheck:
    metadata_fps: float
    expected_fps: float
    tolerance: float
    cross_check_fps: Optional[float] = None
    agrees_within_tolerance: Optional[bool] = None


@dataclass
class ScaleCheck:
    start_x_px: int
    finish_x_px: int
    known_distance_m: float
    meters_per_pixel: float


def read_metadata_fps(video_path: Path) -> float:
    """Reads the fps the video container itself reports."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def fps_from_tick_frames(frame_a: int, frame_b: int, seconds_apart: float) -> float:
    """Independent fps cross-check: given two frame numbers marking known
    time instants (e.g. whole-second ticks on a filmed stopwatch) and the
    real time elapsed between them, compute the actual capture rate. Does
    not touch container metadata at all.
    """
    frame_delta = abs(frame_b - frame_a)
    if frame_delta == 0:
        raise ValueError("frame_a and frame_b must be different frames.")
    if seconds_apart <= 0:
        raise ValueError("seconds_apart must be positive.")
    return frame_delta / seconds_apart


def verify_fps(
    video_path: Path,
    expected_fps: float = 240.0,
    tolerance: float = 5.0,
    frame_a: Optional[int] = None,
    frame_b: Optional[int] = None,
    seconds_apart: Optional[float] = None,
) -> FpsCheck:
    """Runs the metadata check, and the independent tick-frame cross-check
    if tick frame numbers are supplied. Warns rather than raises on
    disagreement - the right response to a bad calibration is a human
    decision, not a crashed script.
    """
    metadata_fps = read_metadata_fps(video_path)
    if abs(metadata_fps - expected_fps) > tolerance:
        logger.warning(
            "Metadata fps (%.2f) differs from expected (%.2f) by more than %.1f.",
            metadata_fps, expected_fps, tolerance,
        )
    else:
        logger.info("Metadata fps: %.2f (expected ~%.2f)", metadata_fps, expected_fps)

    result = FpsCheck(metadata_fps=metadata_fps, expected_fps=expected_fps, tolerance=tolerance)

    if frame_a is not None and frame_b is not None and seconds_apart is not None:
        cross_check_fps = fps_from_tick_frames(frame_a, frame_b, seconds_apart)
        agrees = abs(cross_check_fps - metadata_fps) <= tolerance
        result.cross_check_fps = cross_check_fps
        result.agrees_within_tolerance = agrees
        log = logger.info if agrees else logger.warning
        log(
            "Tick-frame cross-check fps: %.2f (metadata: %.2f, %s within %.1f tolerance)",
            cross_check_fps, metadata_fps,
            "agrees" if agrees else "does NOT agree", tolerance,
        )

    return result


def compute_scale(start_x_px: int, finish_x_px: int, known_distance_m: float) -> ScaleCheck:
    """Computes meters-per-pixel from two calibration pixel coordinates and
    the known real-world distance between them.
    """
    pixel_span = abs(finish_x_px - start_x_px)
    if pixel_span == 0:
        raise ValueError("start_x_px and finish_x_px must be different.")
    if known_distance_m <= 0:
        raise ValueError("known_distance_m must be positive.")
    meters_per_pixel = known_distance_m / pixel_span
    logger.info(
        "Scale: %.2fm across %d px -> %.5f m/px", known_distance_m, pixel_span, meters_per_pixel,
    )
    return ScaleCheck(
        start_x_px=start_x_px,
        finish_x_px=finish_x_px,
        known_distance_m=known_distance_m,
        meters_per_pixel=meters_per_pixel,
    )


def save_calibration(
    video_path: Path,
    fps_check: Optional[FpsCheck] = None,
    scale_check: Optional[ScaleCheck] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Writes (or updates) a JSON calibration file for a session. Reruns
    for the same video merge into the existing file rather than clobbering
    an fps-only or scale-only calibration already saved there.
    """
    output_path = output_path or video_path.with_name(f"{video_path.stem}_calibration.json")

    data = {}
    if output_path.exists():
        data = json.loads(output_path.read_text())

    data["video"] = str(video_path)
    if fps_check is not None:
        data["fps"] = asdict(fps_check)
    if scale_check is not None:
        data["scale"] = asdict(scale_check)

    output_path.write_text(json.dumps(data, indent=2))
    logger.info("Saved calibration: %s", output_path)
    return output_path


def load_calibration(path: Path) -> dict:
    return json.loads(path.read_text())
