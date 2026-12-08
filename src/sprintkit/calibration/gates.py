"""Photocell (timing gate) calibration: align the video with gate splits and correct the distance scale."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sprintkit.context import Gate
from sprintkit.kinematics.signal import crossing_time


@dataclass
class GateFit:
    mode: str
    k: float
    """Multiply provisional video distances by k to match the gates."""
    t_zero: float
    """Video time (s) corresponding to photocell time 0."""
    s_anchor: float
    """Provisional video distance at the anchor time."""
    d_anchor: float
    """True distance (m) at the anchor time."""
    rel_sigma: float
    rows: list[dict] = field(default_factory=list)
    t_zero_uncertainty_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def true_distance(self, s: np.ndarray) -> np.ndarray:
        return self.d_anchor + self.k * (np.asarray(s) - self.s_anchor)

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "scale_correction": round(self.k, 4),
            "t_zero_video_s": round(self.t_zero, 4),
            "rel_sigma": round(self.rel_sigma, 4),
            "t_zero_uncertainty_s": round(self.t_zero_uncertainty_s, 3),
            "gates": self.rows,
            "warnings": self.warnings,
        }


def _at(t: np.ndarray, s: np.ndarray, when: float) -> float:
    ok = np.isfinite(s)
    if not ok.any() or when < t[ok][0] or when > t[ok][-1]:
        return np.nan
    return float(np.interp(when, t[ok], s[ok]))


def _fit_k(x: np.ndarray, d: np.ndarray) -> float:
    return float(np.sum(d * x) / np.sum(x * x))


def fit_gates(
    t: np.ndarray, s: np.ndarray, gates: list[Gate], zero: str, t_onset: float | None
) -> GateFit | None:
    """`s` is the provisional (video-scale) distance of the athlete over real time `t`."""
    if not gates:
        return None
    warnings: list[str] = []
    dist = np.array([g.distance_m for g in gates])
    times = np.array([g.time_s for g in gates])

    if zero == "movement":
        if t_onset is None:
            warnings.append(
                "Gate times are relative to first movement, but no start from rest was found in the video. "
                "Fitting the time offset instead."
            )
            zero = "free"
        else:
            # `s` is measured from the start line (0 m), so gate distances map directly: d = k * s.
            x = np.array([_at(t, s, t_onset + tg) for tg in times])
            use = np.isfinite(x) & (dist > 0) & (x > 0)
            if not use.any():
                return GateFit(
                    "movement", 1.0, t_onset, 0.0, 0.0, 1.0, [], ["No gate falls inside the video."]
                )
            k = _fit_k(x[use], dist[use])
            fit = GateFit("movement", k, t_onset, 0.0, 0.0, 0.0, warnings=warnings)
            ks = dist[use] / x[use]

    if zero == "free":
        if len(gates) < 3:
            return GateFit(
                "free", 1.0, 0.0, 0.0, 0.0, 1.0, [],
                warnings + ["Need at least 3 gates to fit both the time offset and the scale."],
            )  # fmt: skip
        dd = dist - dist[0]
        dt = times - times[0]
        best = None
        tried: list[tuple[float, float]] = []
        ok_t = t[np.isfinite(s)]
        for tz in ok_t:
            if tz + dt[-1] > ok_t[-1]:
                break
            sz = _at(t, s, tz)
            x = np.array([_at(t, s, tz + d) - sz for d in dt[1:]])
            if not np.all(np.isfinite(x)) or np.any(x <= 0):
                continue
            k = _fit_k(x, dd[1:])
            if not 0.5 < k < 2.0:
                continue
            sse = float(np.sum((k * x - dd[1:]) ** 2))
            tried.append((float(tz), sse))
            if best is None or sse < best[0]:
                best = (sse, tz, sz, k, dd[1:] / x)
        if best is None:
            return GateFit("free", 1.0, 0.0, 0.0, 0.0, 1.0, [], warnings + ["Gates could not be matched."])
        _, tz, sz, k, ks = best
        # Range of offsets that fit about as well, allowing ~3 cm RMS of pose noise per gate.
        near = [z for z, e in tried if e <= 1.5 * best[0] + len(dd) * 0.03**2]
        spread = (max(near) - min(near)) / 2
        if spread > 0.05:
            warnings.append(
                "The photocell time offset is poorly determined (the athlete runs at nearly constant speed "
                "between gates). Scale is corrected, but absolute distances/times may be shifted."
            )
        fit = GateFit("free", k, tz - times[0], sz, float(dist[0]), 0.0, warnings=warnings)
        fit.t_zero_uncertainty_s = float(spread)

    fit.rel_sigma = float(max(0.01, np.std(ks) / np.sqrt(len(ks)))) if len(ks) > 1 else 0.02
    true = fit.true_distance(s)
    for g in gates:
        crossing = crossing_time(t, true, g.distance_m) if g.distance_m > fit.d_anchor else None
        # The anchor gate (0 m in 'movement' mode, the first gate in 'free' mode) matches by construction.
        anchor = g.time_s if g.distance_m == fit.d_anchor else None
        video = crossing - fit.t_zero if crossing is not None else anchor
        fit.rows.append(
            {
                "distance_m": g.distance_m,
                "gate_time_s": g.time_s,
                "video_time_s": None if video is None else round(video, 4),
                "residual_ms": None if video is None else round((video - g.time_s) * 1000, 1),
            }
        )
    return fit


def gate_knots(t: np.ndarray, s_true: np.ndarray, fit: GateFit) -> tuple[np.ndarray, np.ndarray] | None:
    """(video distance, gate distance) knots at each gate time, used to pin the curve to the splits."""
    knots_s, knots_d = [], []
    for row in fit.rows:
        if row["video_time_s"] is None:
            continue
        if fit.mode == "movement" and row["distance_m"] <= fit.d_anchor:
            # Time 0 is the first movement, when the hip is still behind the line - not a 0 m crossing.
            continue
        knots_s.append(_at(t, s_true, fit.t_zero + row["gate_time_s"]))
        knots_d.append(row["distance_m"])
    ks, kd = np.array(knots_s), np.array(knots_d)
    if len(ks) < 2 or not np.all(np.isfinite(ks)) or np.any(np.diff(ks) <= 0):
        return None
    return ks, kd


def apply_knots(s: np.ndarray, knots: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Piecewise-linear warp through the knots, extrapolating with the first/last segment slope."""
    ks, kd = knots
    s = np.asarray(s, dtype=np.float64)
    out = np.interp(s, ks, kd)
    lo, hi = s < ks[0], s > ks[-1]
    out[lo] = kd[0] + (s[lo] - ks[0]) * (kd[1] - kd[0]) / (ks[1] - ks[0])
    out[hi] = kd[-1] + (s[hi] - ks[-1]) * (kd[-1] - kd[-2]) / (ks[-1] - ks[-2])
    return out
