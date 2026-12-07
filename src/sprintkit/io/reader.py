"""Frame decoding with rotation handling."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np


def _rotate(img: np.ndarray, rotation: int) -> np.ndarray:
    # PyAV reports the display-matrix rotation counter-clockwise.
    k = {90: 1, 180: 2, 270: 3}.get(rotation % 360, 0)
    return np.ascontiguousarray(np.rot90(img, k)) if k else img


def iter_frames(
    path: str | Path, start: int = 0, stop: int | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR image) in presentation order."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if idx < start:
                continue
            if stop is not None and idx >= stop:
                break
            img = frame.to_ndarray(format="bgr24")
            yield idx, _rotate(img, int(getattr(frame, "rotation", 0) or 0))


def read_frame(path: str | Path, index: int) -> np.ndarray:
    for _, img in iter_frames(path, start=index, stop=index + 1):
        return img
    raise IndexError(f"frame {index} not found in {path}")
