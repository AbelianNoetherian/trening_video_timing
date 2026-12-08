"""Start detection: forward-confirm a real start, then backtrace to the last static frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StartResult:
    kind: str  # 'rest' (start from stillness), 'flying' (already moving) or 'manual'
    onset_idx: int | None = None
    """Last frame where the athlete was still static (motion starts right after it)."""
    onset_time: float | None = None
    confirm_idx: int | None = None
    sigma_s: float = 0.0

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "frame": self.onset_idx,
            "time_s": None if self.onset_time is None else round(self.onset_time, 4),
            "sigma_ms": round(self.sigma_s * 1000, 1),
        }


def detect_start(
    t: np.ndarray,
    torso: np.ndarray,
    forward: np.ndarray,
    fps: float,
    confirm_dist: float = 0.5,
    confirm_window_s: float = 1.0,
    rest_window_s: float = 0.3,
    manual_frame: int | None = None,
) -> StartResult:
    """
    torso:   (T, 2) torso position in metres (lightly filtered, camera-compensated).
    forward: (T,) forward distance in metres (lightly filtered).
    """
    frame_sigma = (1 / fps) / np.sqrt(12)
    if manual_frame is not None:
        return StartResult("manual", manual_frame, float(t[manual_frame]), None, frame_sigma)

    valid = np.flatnonzero(np.isfinite(forward) & np.all(np.isfinite(torso), axis=1))
    if len(valid) < 3:
        return StartResult("flying")
    i0 = valid[0]
    rest_n = max(3, int(rest_window_s * fps))
    window = max(2, int(confirm_window_s * fps))

    # Forward confirmation: the athlete has covered `confirm_dist` within `confirm_window_s`.
    confirm = None
    for i in valid:
        j = max(i0, i - window)
        if np.isfinite(forward[j]) and forward[i] - np.nanmin(forward[j : i + 1]) > confirm_dist:
            confirm = int(i)
            break
    if confirm is None or confirm - i0 < rest_n:
        return StartResult("flying")

    # Rest reference: the torso position in the still window just before movement. Search backwards from
    # the confirmation for a window whose spread is small.
    still = None
    for end in range(confirm - 1, i0 + rest_n - 1, -1):
        seg = torso[end - rest_n + 1 : end + 1]
        if np.all(np.isfinite(seg)) and np.max(np.linalg.norm(seg - np.median(seg, 0), axis=1)) < 0.04:
            still = (end - rest_n + 1, end + 1)
            break
    if still is None:
        return StartResult("flying")
    seg = torso[still[0] : still[1]]
    ref = np.median(seg, axis=0)
    noise = max(0.015, 4 * float(np.std(np.linalg.norm(seg - ref, axis=1))))

    # Backtrace from the confirmation to the last frame still within the rest tolerance.
    onset = still[1] - 1
    for j in range(confirm, still[0] - 1, -1):
        if np.isfinite(torso[j, 0]) and np.linalg.norm(torso[j] - ref) <= noise:
            onset = j
            break
    # The tolerance trips only after a few cm of movement. Refine by fitting constant acceleration from
    # rest, d = a/2 (t - t0)^2, i.e. sqrt(d) linear in t, to the first ~20 cm and extrapolating to d = 0.
    onset_time = float(t[onset])
    disp = np.linalg.norm(torso - ref, axis=1)
    sel = [j for j in range(onset, confirm + 1) if np.isfinite(disp[j]) and noise * 0.5 <= disp[j] <= 0.2]
    if len(sel) >= 4:
        slope, intercept = np.polyfit(t[sel], np.sqrt(disp[sel]), 1)
        if slope > 0:
            t0 = -intercept / slope
            onset_time = float(np.clip(t0, t[still[0]], t[min(onset + 1, len(t) - 1)]))
            onset = int(np.searchsorted(t, onset_time, side="right") - 1)
    # One frame of detection uncertainty on top of frame quantisation.
    sigma = float(np.hypot(frame_sigma, 1 / fps))
    return StartResult("rest", int(onset), onset_time, confirm, sigma)
