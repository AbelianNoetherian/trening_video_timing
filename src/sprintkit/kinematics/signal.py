"""Signal utilities: gap filling, zero-lag Butterworth filtering, run detection."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start, end_exclusive)] of consecutive True values."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate NaN gaps of at most `max_gap` samples along axis 0 (interior gaps only)."""
    x = np.array(x, dtype=np.float64, copy=True)
    flat = x.reshape(len(x), -1)
    idx = np.arange(len(x))
    for c in range(flat.shape[1]):
        col = flat[:, c]
        finite = np.isfinite(col)
        if finite.sum() < 2:
            continue
        for a, b in runs(~finite):
            if a == 0 or b == len(col) or b - a > max_gap:
                continue
            col[a:b] = np.interp(idx[a:b], idx[finite], col[finite])
    return flat.reshape(x.shape)


def lowpass(x: np.ndarray, fs: float, fc: float, order: int = 2) -> np.ndarray:
    """Zero-lag Butterworth low-pass (filtfilt, so effective order is 2x) along axis 0.
    Applied separately to each finite segment; short segments are left unfiltered."""
    x = np.asarray(x, dtype=np.float64)
    if fc >= 0.45 * fs:
        return x.copy()
    b, a = butter(order, fc / (fs / 2))
    padlen = 3 * max(len(a), len(b))
    out = np.full_like(x, np.nan)
    flat_in = x.reshape(len(x), -1)
    flat_out = out.reshape(len(x), -1)
    for c in range(flat_in.shape[1]):
        col = flat_in[:, c]
        for s, e in runs(np.isfinite(col)):
            seg = col[s:e]
            if e - s > padlen + 1:
                # Reflect-pad by about one cut-off period to tame edge transients.
                pad = min(e - s - 1, max(padlen, int(fs / fc)))
                flat_out[s:e, c] = filtfilt(b, a, seg, padtype="odd", padlen=pad)
            else:
                flat_out[s:e, c] = seg
    return out


def derivative(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Central-difference derivative along axis 0 (NaN-aware: NaN where neighbours are missing)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    for s, e in runs(np.isfinite(x) if x.ndim == 1 else np.all(np.isfinite(x.reshape(len(x), -1)), axis=1)):
        if e - s >= 2:
            out[s:e] = np.gradient(x[s:e], t[s:e], axis=0)
    return out


def derivative_noise_gain(fs: float, fc: float) -> float:
    """Std of the derivative of unit-variance white noise after an ideal low-pass at fc:
    sigma_v = sigma_x * gain (units 1/s)."""
    fc = min(fc, fs / 2)
    return float(2 * np.pi * np.sqrt(2 * fc**3 / (3 * fs)))


def rolling_quantile(x: np.ndarray, window: int, q: float) -> np.ndarray:
    """Centered rolling quantile ignoring NaN."""
    x = np.asarray(x, dtype=np.float64)
    half = max(1, window // 2)
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - half) : i + half + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = np.quantile(seg, q)
    return out


def crossing_time(t: np.ndarray, y: np.ndarray, level: float, start: int = 0) -> float | None:
    """First time (linearly interpolated) at or after index `start` where y reaches `level` from below."""
    for i in range(max(start, 1), len(y)):
        y0, y1 = y[i - 1], y[i]
        if np.isfinite(y0) and np.isfinite(y1) and y0 < level <= y1:
            return float(t[i - 1] + (level - y0) / (y1 - y0) * (t[i] - t[i - 1]))
    return None
