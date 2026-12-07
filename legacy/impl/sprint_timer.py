"""
sprint_timer.py - Frame-accurate sprint timing from 240fps video.

Detects the first-movement frame (via motion in a start-zone ROI) and the
finish-line-crossing frame (via a colored marker worn at torso height),
then reports elapsed time using the video's verified capture frame rate.

Always sanity-check automated detections against the saved review frames
before trusting a time - marker tracking and motion detection both need
per-lighting-condition tuning, especially the first few times you run this
in a new location or light.

Usage:
    python sprint_timer.py video.mp4 \
        --start-roi 100 200 300 400 \
        --finish-line-x 1450 \
        --marker-hsv-lower 40 80 80 --marker-hsv-upper 80 255 255

Use pick_coordinates.py first to read off the ROI and finish-line pixel
coordinates by clicking on a still frame from your own footage.

Requires: opencv-python, numpy
    pip install opencv-python numpy --break-system-packages
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sprint_timer")


@dataclass
class TimingResult:
    start_frame: int
    finish_frame: int
    fps: float
    elapsed_s: float


def verify_fps(
    cap: cv2.VideoCapture, expected_fps: float, tolerance: float = 5.0
) -> float:
    """Reads the video's actual capture fps and warns if it doesn't match
    what you expected - phones sometimes silently drop below the requested
    slow-mo rate in low light, and this timer trusts whatever the file
    reports, not the number you asked for."""
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    if abs(actual_fps - expected_fps) > tolerance:
        logger.warning(
            "Video reports %.1f fps, expected ~%.1f fps - using the video's "
            "own metadata for timing, but check lighting/camera settings "
            "if this keeps happening.",
            actual_fps,
            expected_fps,
        )
    else:
        logger.info("Confirmed capture rate: %.1f fps", actual_fps)
    return actual_fps


def compute_roi_diffs(
    cap: cv2.VideoCapture, roi: tuple[int, int, int, int]
) -> np.ndarray:
    """Streams through the video once, returning the mean absolute
    grayscale frame-to-frame difference within roi for every frame after
    the first. Kept separate from onset detection so the thresholds can
    be tuned and re-evaluated without re-reading the video."""
    x1, y1, x2, y2 = roi
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    ok, prev_frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read the first frame - check the video path.")
    prev_gray = cv2.cvtColor(prev_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    diffs = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        diffs.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
        prev_gray = gray

    return np.array(diffs)  # diffs[i] is the diff for frame (i + 1)


def find_motion_onset(
    diffs: np.ndarray,
    peak_threshold: float = 12.0,
    sustain_threshold: float = 3.0,
    confirm_frames: int = 2,
) -> int:
    """Finds the first frame whose diff exceeds peak_threshold, confirmed
    by the following `confirm_frames` frames staying above the lower
    sustain_threshold. Two thresholds rather than one: a moving body's
    single biggest frame-to-frame jump is usually right at the start, then
    diffs settle lower as the motion continues - requiring every frame to
    re-clear the same high bar would miss real, sustained motion. The
    lower sustain_threshold still rules out a one-frame flicker (an
    autoexposure adjustment, a shadow, a bug) confidently."""
    for i in range(len(diffs) - confirm_frames):
        if diffs[i] > peak_threshold:
            following = diffs[i + 1 : i + 1 + confirm_frames]
            if np.all(following > sustain_threshold):
                start_frame = i + 1  # diffs[i] corresponds to frame (i + 1)
                logger.info(
                    "Start motion detected at frame %d (diff %.2f, confirmed by next %d frames)",
                    start_frame,
                    diffs[i],
                    confirm_frames,
                )
                return start_frame
    raise RuntimeError(
        "No confirmed motion onset found in the start ROI - "
        "check the ROI coordinates and thresholds."
    )


def detect_start_frame(
    cap: cv2.VideoCapture,
    roi: tuple[int, int, int, int],
    peak_threshold: float = 12.0,
    sustain_threshold: float = 3.0,
    confirm_frames: int = 2,
) -> int:
    """Convenience wrapper: computes ROI diffs, then finds the confirmed
    motion onset frame."""
    diffs = compute_roi_diffs(cap, roi)
    return find_motion_onset(diffs, peak_threshold, sustain_threshold, confirm_frames)


def detect_finish_frame(
    cap: cv2.VideoCapture,
    start_frame: int,
    finish_line_x: int,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    min_marker_area: int = 30,
) -> int:
    """Finds the first frame after start_frame where the tracked marker's
    centroid crosses finish_line_x. The marker should be worn at torso
    height, matching the athletics convention of timing to torso crossing
    rather than hands or feet."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)

    frame_idx = start_frame
    last_centroid_x = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= min_marker_area:
                moments = cv2.moments(largest)
                centroid_x = moments["m10"] / moments["m00"]

                if last_centroid_x is not None and _crossed(
                    last_centroid_x, centroid_x, finish_line_x
                ):
                    logger.info(
                        "Finish line crossed at frame %d (marker x=%.0f)",
                        frame_idx,
                        centroid_x,
                    )
                    return frame_idx

                last_centroid_x = centroid_x

        frame_idx += 1

    raise RuntimeError(
        "Marker never crossed finish_line_x - check the HSV "
        "range, lighting, and that the marker stayed visible "
        "all the way through the finish."
    )


def _crossed(prev_x: float, curr_x: float, line_x: float) -> bool:
    """True if the marker moved from one side of line_x to the other
    between two consecutive frames, regardless of direction of travel."""
    return (prev_x - line_x) * (curr_x - line_x) <= 0


def save_review_frames(
    video_path: Path, start_frame: int, finish_frame: int, output_dir: Path
) -> None:
    """Saves the two decisive frames as images so you can eyeball the
    detection before trusting the time - do this every session until
    you're confident the thresholds are dialed in for your setup."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))

    for label, frame_num in (("start", start_frame), ("finish", finish_frame)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ok, frame = cap.read()
        if ok:
            out_path = output_dir / f"{video_path.stem}_{label}_frame{frame_num}.jpg"
            cv2.imwrite(str(out_path), frame)
            logger.info("Saved review frame: %s", out_path)
    cap.release()


def time_sprint(
    video_path: Path,
    start_roi: tuple[int, int, int, int],
    finish_line_x: int,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    expected_fps: float = 240.0,
) -> TimingResult:
    """Runs the full pipeline: verify fps, detect start, detect finish,
    compute elapsed time, save review frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = verify_fps(cap, expected_fps)
    start_frame = detect_start_frame(cap, start_roi)
    finish_frame = detect_finish_frame(
        cap, start_frame, finish_line_x, hsv_lower, hsv_upper
    )
    cap.release()

    elapsed_s = (finish_frame - start_frame) / fps
    logger.info(
        "Elapsed time: %.3f s (%d frames @ %.1f fps)",
        elapsed_s,
        finish_frame - start_frame,
        fps,
    )

    save_review_frames(
        video_path, start_frame, finish_frame, video_path.parent / "review_frames"
    )

    return TimingResult(start_frame, finish_frame, fps, elapsed_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Frame-accurate sprint timing from 240fps video."
    )
    parser.add_argument("video", type=Path, help="Path to the video file.")
    parser.add_argument(
        "--start-roi",
        type=int,
        nargs=4,
        required=True,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Bounding box around the athlete at the start.",
    )
    parser.add_argument(
        "--finish-line-x",
        type=int,
        required=True,
        help="Pixel x-coordinate of the finish line in frame.",
    )
    parser.add_argument(
        "--marker-hsv-lower", type=int, nargs=3, required=True, metavar=("H", "S", "V")
    )
    parser.add_argument(
        "--marker-hsv-upper", type=int, nargs=3, required=True, metavar=("H", "S", "V")
    )
    parser.add_argument("--expected-fps", type=float, default=240.0)
    args = parser.parse_args()

    result = time_sprint(
        video_path=args.video,
        start_roi=tuple(args.start_roi),
        finish_line_x=args.finish_line_x,
        hsv_lower=tuple(args.marker_hsv_lower),
        hsv_upper=tuple(args.marker_hsv_upper),
        expected_fps=args.expected_fps,
    )
    print(
        f"\n{result.elapsed_s:.3f} s  ({result.finish_frame - result.start_frame} frames @ {result.fps:.1f} fps)"
    )


if __name__ == "__main__":
    main()
