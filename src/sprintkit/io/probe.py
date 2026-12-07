"""Probe a video file and work out the *real* time of every frame.

Phones store high-frame-rate footage in several ways, and timing is only as good as this step:

* Original high-fps file: presentation timestamps (PTS) are spaced 1/capture_fps apart.
  -> use the PTS directly (also handles variable frame rate).
* Re-encoded slow-motion file (e.g. Samsung Gallery "save", messaging apps): every captured frame is
  kept but the PTS are stretched to ~30 fps playback. Android keeps the true rate in the
  ``com.android.capture.fps`` tag. -> frame i happens at i / capture_fps.
* User override: frame i happens at i / user_fps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import av
import numpy as np

CAPTURE_FPS_TAGS = ("com.android.capture.fps", "com.apple.quicktime.capture-fps")


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    n_frames: int
    codec: str
    rotation: int
    container_fps: float
    """Playback rate implied by the container timestamps."""
    capture_fps: float | None
    """Capture rate stored in the file metadata by the phone, if any."""
    fps: float
    """Real-world frames per second used for all timing."""
    timebase_source: str
    """'user', 'capture_tag_slowmo', 'pts' or 'pts_vfr'."""
    slowmo_factor: float
    """How many times slower than real time the file plays back (1.0 = real time)."""
    creation_time: str | None
    timestamps: np.ndarray = field(repr=False)
    """Real time in seconds of every frame, starting at 0."""
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        """Real-world duration covered by the frames."""
        return float(self.timestamps[-1]) if self.n_frames else 0.0

    @property
    def frame_period_s(self) -> float:
        return 1.0 / self.fps

    def summary(self) -> dict:
        data = asdict(self)
        data.pop("timestamps")
        data["duration_s"] = round(self.duration_s, 4)
        return data


def _parse_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def probe_video(path: str | Path, fps_override: float | None = None) -> VideoInfo:
    path = Path(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        meta = {**container.metadata, **stream.metadata}
        capture_fps = next((_parse_float(meta.get(tag)) for tag in CAPTURE_FPS_TAGS if meta.get(tag)), None)
        codec = stream.codec_context.name
        time_base = float(stream.time_base)
        pts = np.array(
            sorted(p.pts for p in container.demux(stream) if p.pts is not None and p.size > 0),
            dtype=np.float64,
        )
        creation_time = meta.get("creation_time")

    with av.open(str(path)) as container:
        first = next(container.decode(video=0))
        rotation = int(getattr(first, "rotation", 0) or 0) % 360
        width, height = first.width, first.height
        if rotation in (90, 270):
            width, height = height, width

    n_frames = len(pts)
    if n_frames < 2:
        raise ValueError(f"{path.name}: video has fewer than 2 frames")

    pts_s = (pts - pts[0]) * time_base
    deltas = np.diff(pts_s)
    median_dt = float(np.median(deltas))
    container_fps = 1.0 / median_dt
    warnings: list[str] = []

    if fps_override:
        fps = float(fps_override)
        source = "user"
        timestamps = np.arange(n_frames) / fps
        detected = capture_fps or container_fps
        if abs(detected - fps) / fps > 0.05:
            warnings.append(
                f"Using user-supplied {fps:g} fps; the file suggests {detected:.1f} fps "
                f"(capture tag: {capture_fps}, timestamps: {container_fps:.1f})."
            )
    elif capture_fps and container_fps < 0.8 * capture_fps:
        fps = capture_fps
        source = "capture_tag_slowmo"
        timestamps = np.arange(n_frames) / fps
        warnings.append(
            f"Slow-motion playback is baked into this file ({container_fps:.1f} fps playback, "
            f"{capture_fps:g} fps capture) - it was probably re-encoded (Gallery edit/share). "
            f"Assuming every frame is 1/{capture_fps:g} s. If parts of the clip were kept at normal "
            "speed this is wrong for those parts; prefer the untouched original from DCIM/Camera."
        )
    else:
        fps = container_fps
        timestamps = pts_s
        irregular = np.abs(deltas - median_dt) > 0.25 * median_dt
        if irregular.mean() > 0.02:
            source = "pts_vfr"
            warnings.append(
                f"Variable frame rate: {irregular.mean():.0%} of frame intervals deviate >25% from the "
                f"median ({median_dt * 1000:.2f} ms). Per-frame timestamps are used."
            )
        else:
            source = "pts"
        if capture_fps and abs(container_fps - capture_fps) / capture_fps > 0.05:
            warnings.append(
                f"Timestamps give {container_fps:.1f} fps but the phone reports {capture_fps:g} fps capture. "
                "The phone may have dropped the frame rate (e.g. in low light)."
            )

    if fps < 50:
        warnings.append(
            f"{fps:.0f} fps: ground contact times cannot be measured; event timing is +-{500 / fps:.0f} ms."
        )
    elif fps < 100:
        warnings.append(
            f"{fps:.0f} fps: ground contact times are low-confidence (frame = {1000 / fps:.1f} ms)."
        )

    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        n_frames=n_frames,
        codec=codec,
        rotation=rotation,
        container_fps=round(container_fps, 4),
        capture_fps=capture_fps,
        fps=float(fps),
        timebase_source=source,
        slowmo_factor=round(fps / container_fps, 3) if source == "capture_tag_slowmo" else 1.0,
        creation_time=creation_time,
        timestamps=timestamps,
        warnings=warnings,
    )
