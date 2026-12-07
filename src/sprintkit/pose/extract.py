"""Two-pass extraction: (1) detect people + estimate camera motion, pick the athlete; (2) pose the athlete."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sprintkit.io.probe import VideoInfo
from sprintkit.io.reader import iter_frames
from sprintkit.pose import camera_motion as cm
from sprintkit.pose.backend import PoseBackend
from sprintkit.pose.skeleton import N_KPTS
from sprintkit.pose.tracking import interpolate_boxes, select_athlete, track_detections

Progress = Callable[[str, float], None]
CACHE_VERSION = 1


@dataclass
class PoseData:
    keypoints: np.ndarray  # (T, 26, 2) pixels, NaN where the athlete is not posed
    scores: np.ndarray  # (T, 26)
    boxes: np.ndarray  # (T, 4) athlete box, NaN where unknown
    interframe: np.ndarray  # (T, 2, 3) camera transform frame t-1 -> t (identity if static)
    camera_mode: str  # 'static' | 'panning'
    camera_stats: dict = field(default_factory=dict)
    backend: str = ""
    n_detection_frames: int = 0
    other_people_max: int = 0

    def save(self, path: Path, key: str) -> None:
        np.savez_compressed(
            path,
            keypoints=self.keypoints,
            scores=self.scores,
            boxes=self.boxes,
            interframe=self.interframe,
            meta=json.dumps(
                {
                    "key": key,
                    "camera_mode": self.camera_mode,
                    "camera_stats": self.camera_stats,
                    "backend": self.backend,
                    "n_detection_frames": self.n_detection_frames,
                    "other_people_max": self.other_people_max,
                }
            ),
        )

    @classmethod
    def load(cls, path: Path, key: str | None) -> PoseData | None:
        """Load a cache file; `key=None` accepts any key."""
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.pop("key") != key and key is not None:
                return None
            return cls(
                keypoints=data["keypoints"],
                scores=data["scores"],
                boxes=data["boxes"],
                interframe=data["interframe"],
                **meta,
            )


def cache_key(info: VideoInfo, backend_name: str, det_stride: int, camera_mode: str, hint, trim) -> str:
    stat = Path(info.path).stat()
    raw = json.dumps(
        [
            CACHE_VERSION,
            Path(info.path).name,
            stat.st_size,
            info.n_frames,
            backend_name,
            det_stride,
            camera_mode,
            hint,
            trim,
        ]  # fmt: skip
    )
    return hashlib.sha1(raw.encode()).hexdigest()


def default_det_stride(fps: float) -> int:
    return max(1, round(fps / 60))


def extract_pose(
    info: VideoInfo,
    backend: PoseBackend,
    camera_mode: str = "auto",
    det_stride: int | None = None,
    hint: tuple[int, float, float] | None = None,
    trim: tuple[int, int] | None = None,
    progress: Progress | None = None,
) -> PoseData:
    progress = progress or (lambda msg, frac: None)
    n = info.n_frames
    start, stop = (trim[0], min(trim[1], n)) if trim else (0, n)
    stride = det_stride or default_det_stride(info.fps)
    max_gap = max(2, round(0.6 * info.fps))  # frames; tolerate ~0.6 s occlusions

    # Pass 1: detection every `stride` frames, camera motion between every pair of frames.
    detections: dict[int, np.ndarray] = {}
    interframe = np.repeat(cm.IDENTITY[None], n, axis=0)
    failed_motion = 0
    prev_gray = None
    last_boxes = np.zeros((0, 5))
    for idx, img in iter_frames(info.path, start, stop):
        if (idx - start) % stride == 0 or idx == stop - 1:
            last_boxes = backend.detect(img)
            detections[idx] = last_boxes
        if camera_mode != "static":
            gray, scale = cm.to_work_gray(img)
            if prev_gray is not None:
                mask = cm.background_mask(gray.shape, last_boxes, scale)
                m = cm.interframe_transform(prev_gray, gray, mask, scale)
                if m is None:
                    failed_motion += 1
                    m = interframe[idx - 1] if idx - 1 > start else cm.IDENTITY
                interframe[idx] = m
            prev_gray = gray
        progress("Detecting athlete", 0.45 * (idx - start + 1) / (stop - start))

    if camera_mode == "auto":
        mode, stats = cm.classify_camera(interframe[start:stop], info.width, info.fps)
    else:
        mode, stats = camera_mode, {}
    stats["motion_failures"] = failed_motion
    if mode == "static":
        interframe[:] = cm.IDENTITY

    cumulative = cm.cumulative_transforms(interframe)
    tracks = track_detections(detections, max_gap_frames=max_gap)
    athlete = select_athlete(tracks, cumulative, max_gap, hint)
    if athlete is None:
        raise RuntimeError("No person detected in the video.")
    boxes = interpolate_boxes(athlete, n, max_gap)

    # Pass 2: pose estimation on the athlete box in every frame.
    keypoints = np.full((n, N_KPTS, 2), np.nan)
    scores = np.zeros((n, N_KPTS))
    for idx, img in iter_frames(info.path, start, stop):
        box = boxes[idx]
        if np.all(np.isfinite(box)):
            k, s = backend.estimate(img, box[None])
            keypoints[idx], scores[idx] = k[0], s[0]
        progress("Estimating pose", 0.45 + 0.45 * (idx - start + 1) / (stop - start))

    return PoseData(
        keypoints=keypoints,
        scores=scores,
        boxes=boxes,
        interframe=interframe,
        camera_mode=mode,
        camera_stats=stats,
        backend=backend.name,
        n_detection_frames=len(detections),
        other_people_max=max((len(d) - 1 for d in detections.values()), default=0),
    )
