"""Pixel-to-metre scale from several sources, fused by inverse variance."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from sprintkit.context import TwoPointCalibration
from sprintkit.kinematics.signal import rolling_quantile
from sprintkit.pose.skeleton import K

# Segment lengths as a fraction of standing height (Winter, Biomechanics and Motor Control of Human
# Movement, 4th ed.): thigh = hip-knee, shank = knee-ankle, trunk = hip joint to shoulder joint.
SEGMENT_RATIOS = {
    ("hip", "knee"): 0.245,
    ("knee", "ankle"): 0.246,
    ("hip", "shoulder"): 0.288,
}
DEFAULT_HEIGHT_M = 1.75
DEFAULT_HEIGHT_SD_M = 0.07
KEYPOINT_RATIO_REL_SD = 0.05  # keypoint placement vs. joint centres + individual proportions


@dataclass
class ScaleSource:
    name: str
    factor: float  # multiplicative correction relative to the height-based scale
    rel_sigma: float
    detail: str = ""


@dataclass
class ScaleSolution:
    ppm: np.ndarray  # (T,) pixels per metre for every frame
    rel_sigma: float
    sources: list[ScaleSource] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    height_m: float = DEFAULT_HEIGHT_M
    height_assumed: bool = True

    def summary(self) -> dict:
        finite = self.ppm[np.isfinite(self.ppm)]
        return {
            "px_per_m_median": round(float(np.median(finite)), 2) if len(finite) else None,
            "rel_sigma": round(self.rel_sigma, 4),
            "height_m": self.height_m,
            "height_assumed": self.height_assumed,
            "sources": [s.__dict__ for s in self.sources],
            "warnings": self.warnings,
        }


def body_height_px(kpts: np.ndarray, scores: np.ndarray, min_score: float = 0.4) -> np.ndarray:
    """Per-frame estimate of the athlete's standing height in pixels from segment lengths."""
    estimates = []
    for (a, b), ratio in SEGMENT_RATIOS.items():
        for side in ("left", "right"):
            ia, ib = K[f"{side}_{a}"], K[f"{side}_{b}"]
            length = np.linalg.norm(kpts[:, ia] - kpts[:, ib], axis=1)
            ok = (scores[:, ia] >= min_score) & (scores[:, ib] >= min_score)
            estimates.append(np.where(ok, length / ratio, np.nan))
    stack = np.vstack(estimates)
    enough = np.sum(np.isfinite(stack), axis=0) >= 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    return np.where(enough, med, np.nan)


def solve_scale(
    kpts: np.ndarray,
    scores: np.ndarray,
    fps: float,
    camera_mode: str,
    height_m: float | None,
    calibration: TwoPointCalibration | None = None,
) -> ScaleSolution:
    notes: list[str] = []
    height = height_m or DEFAULT_HEIGHT_M
    height_rel = 0.0 if height_m else DEFAULT_HEIGHT_SD_M / DEFAULT_HEIGHT_M
    rel_h = float(np.hypot(KEYPOINT_RATIO_REL_SD, height_rel))

    raw = body_height_px(kpts, scores)
    # Segments are only ever foreshortened (never longer), so a high rolling quantile is robust.
    window = max(5, int(0.5 * fps))
    h_px = rolling_quantile(raw, window, 0.8)
    if np.isfinite(h_px).sum() == 0:
        raise RuntimeError("Could not measure the athlete's body size - pose quality too low.")
    if camera_mode == "static":
        base = np.full(len(raw), np.nanmedian(h_px) / height)
    else:
        # Smooth slowly varying scale (athlete distance to the camera changes while panning).
        smooth = rolling_quantile(h_px, max(5, int(1.0 * fps)), 0.5)
        idx = np.arange(len(smooth))
        ok = np.isfinite(smooth)
        base = np.interp(idx, idx[ok], smooth[ok]) / height
        spread = np.nanpercentile(smooth, 90) / np.nanpercentile(smooth, 10)
        if spread > 1.3:
            notes.append(
                f"Athlete's apparent size changes by {spread:.1f}x - the camera is not side-on or moves "
                "with the athlete; distances depend on the per-frame body-size scale."
            )

    sources = [
        ScaleSource(
            "athlete_height",
            1.0,
            rel_h,
            f"{height:.2f} m {'(assumed - set your height for better accuracy)' if not height_m else ''}".strip(),
        )
    ]
    if calibration is not None:
        p1, p2 = np.array(calibration.p1), np.array(calibration.p2)
        span = float(np.linalg.norm(p2 - p1))
        ppm_cal = span / calibration.distance_m
        f = min(max(calibration.frame, 0), len(base) - 1)
        factor = ppm_cal / base[f]
        sources.append(
            ScaleSource(
                "two_point",
                float(factor),
                float(np.hypot(0.015, 3.0 / span)),
                f"{calibration.distance_m:g} m over {span:.0f} px",
            )
        )

    log_f = np.array([np.log(s.factor) for s in sources])
    w = np.array([1 / s.rel_sigma**2 for s in sources])
    factor = float(np.exp(np.sum(w * log_f) / w.sum()))
    rel_sigma = float(1 / np.sqrt(w.sum()))
    if len(sources) > 1:
        dev = abs(np.log(sources[1].factor))
        if dev > 2 * np.hypot(sources[0].rel_sigma, sources[1].rel_sigma):
            notes.append(
                f"Two-point calibration and athlete-height scale disagree by {dev:.0%}. Check the clicked "
                "points/distance and the athlete height (or the athlete runs in a different plane)."
            )
    return ScaleSolution(
        ppm=base * factor,
        rel_sigma=rel_sigma,
        sources=sources,
        warnings=notes,
        height_m=height,
        height_assumed=height_m is None,
    )
