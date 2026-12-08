"""Camera-motion estimation from the background, used to support panning footage."""

from __future__ import annotations

import cv2
import numpy as np

WORK_WIDTH = 640
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def to_work_gray(img: np.ndarray) -> tuple[np.ndarray, float]:
    scale = WORK_WIDTH / img.shape[1]
    small = cv2.resize(img, (WORK_WIDTH, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def background_mask(shape: tuple[int, int], boxes: np.ndarray, scale: float, pad: float = 0.25) -> np.ndarray:
    """Mask (255 = usable background) that excludes people."""
    mask = np.full(shape, 255, np.uint8)
    for b in boxes:
        if not np.all(np.isfinite(b[:4])):
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        x1, y1 = (b[0] - pad * w) * scale, (b[1] - pad * h) * scale
        x2, y2 = (b[2] + pad * w) * scale, (b[3] + pad * h) * scale
        cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
    return mask


def interframe_transform(
    prev: np.ndarray, cur: np.ndarray, mask: np.ndarray, scale: float
) -> np.ndarray | None:
    """Similarity transform (2x3, full-resolution pixels) mapping prev-frame coordinates to cur-frame
    coordinates, estimated from background features. None if it cannot be estimated reliably."""
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=mask)
    if pts is None or len(pts) < 20:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    good = status.reshape(-1) == 1
    if good.sum() < 15:
        return None
    m, inliers = cv2.estimateAffinePartial2D(
        pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=2000
    )
    if m is None or inliers is None or inliers.sum() < 12:
        return None
    m = m.astype(np.float64)
    m[:, 2] /= scale
    return m


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the 2x3 transform applying `a` then `b`."""
    a3 = np.vstack([a, [0, 0, 1]])
    b3 = np.vstack([b, [0, 0, 1]])
    return (b3 @ a3)[:2]


def cumulative_transforms(interframe: np.ndarray) -> np.ndarray:
    """interframe[t] maps frame t-1 -> t. Returns cumulative[t] mapping frame 0 -> frame t."""
    out = np.empty_like(interframe)
    out[0] = IDENTITY
    for t in range(1, len(interframe)):
        out[t] = compose(out[t - 1], interframe[t])
    return out


def classify_camera(interframe: np.ndarray, width: int, fps: float) -> tuple[str, dict]:
    """'static' or 'panning' from the amount of background motion."""
    shifts = np.hypot(interframe[:, 0, 2], interframe[:, 1, 2])
    cum = cumulative_transforms(interframe)
    max_offset = float(np.max(np.hypot(cum[:, 0, 2], cum[:, 1, 2])))
    pan_speed = float(np.median(shifts) * fps)  # px per second
    stats = {"max_offset_px": round(max_offset, 1), "median_pan_px_per_s": round(pan_speed, 1)}
    panning = max_offset > 0.06 * width or pan_speed > 0.03 * width
    return ("panning" if panning else "static"), stats
