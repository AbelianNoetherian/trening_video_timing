"""Turn per-frame pose into metric kinematics: distance, velocity, acceleration, events, steps, angles."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from sprintkit.calibration.gates import GateFit, apply_knots, fit_gates, gate_knots
from sprintkit.calibration.scale import ScaleSolution, solve_scale
from sprintkit.context import AnalysisContext
from sprintkit.events.contacts import Contact, detect_contacts
from sprintkit.events.start import StartResult, detect_start
from sprintkit.io.probe import VideoInfo
from sprintkit.kinematics.angles import compute_angles
from sprintkit.kinematics.signal import (
    crossing_time,
    derivative,
    derivative_noise_gain,
    fill_gaps,
    lowpass,
)
from sprintkit.pose.camera_motion import compose
from sprintkit.pose.extract import PoseData
from sprintkit.pose.skeleton import ARM_PAIRS, LEG_PAIRS, K

FC_KEYPOINTS = 12.0  # Hz, joint angles
FC_FOOT = 20.0  # Hz, foot position for contact detection (sharp touchdown/toe-off edges)
FC_LIGHT = 10.0  # Hz, start detection
FC_DETAIL = 6.0  # Hz, speed incl. within-step fluctuation
FC_TREND = 1.2  # Hz, speed trend (speedometer), acceleration
MIN_SCORE = 0.3
SPLIT_EVERY_M = 5.0
Z95 = 1.96


def _cap(fc: float, fs: float) -> float:
    return min(fc, 0.4 * fs)


@dataclass
class Step:
    index: int
    side: str
    td_frame: int
    to_frame: int
    td_time: float
    distance_m: float
    phase: str
    gct_s: float | None = None
    flight_s: float | None = None
    step_time_s: float | None = None
    step_freq_hz: float | None = None
    step_length_m: float | None = None
    speed_ms: float | None = None
    touchdown_dist_m: float | None = None
    trunk_lean_td: float | None = None
    shin_td: float | None = None
    knee_flexion_td: float | None = None
    thigh_sep_to: float | None = None
    max_swing_thigh: float | None = None
    hip_vertical_range_m: float | None = None
    partial: bool = False
    confidence: float = 0.0


@dataclass
class Kinematics:
    t: np.ndarray
    fps: float
    direction: int
    camera_mode: str
    valid: np.ndarray  # frames where the athlete is tracked
    keypoints: np.ndarray  # cleaned + filtered pixels (T, 26, 2)
    scores: np.ndarray
    ppm: np.ndarray  # final px per metre (T,)
    distance: np.ndarray  # metres from the origin (start / start line / first frame)
    speed: np.ndarray  # trend speed (m/s)
    speed_detail: np.ndarray
    accel: np.ndarray
    speed_ci: np.ndarray  # 95% half-width for `speed`
    hip_height: np.ndarray  # metres, relative
    angles: dict[str, np.ndarray]
    start: StartResult
    scale: ScaleSolution
    rel_scale_sigma: float
    origin: str
    start_offset_m: float = 0.0
    gates: GateFit | None = None
    timing: dict = field(default_factory=dict)
    splits: list[dict] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    profile: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- keypoint cleaning


def fix_lr_swaps(kpts: np.ndarray) -> np.ndarray:
    """Swap left/right labels in frames where that matches the previous frame much better."""
    k = kpts.copy()
    for group in (LEG_PAIRS, ARM_PAIRS):
        li = [a for a, _ in group]
        ri = [b for _, b in group]
        prev_l = prev_r = None
        for t in range(len(k)):
            cur_l, cur_r = k[t, li], k[t, ri]
            if prev_l is not None:
                keep = np.nansum(
                    np.linalg.norm(cur_l - prev_l, axis=1) + np.linalg.norm(cur_r - prev_r, axis=1)
                )
                swap = np.nansum(
                    np.linalg.norm(cur_l - prev_r, axis=1) + np.linalg.norm(cur_r - prev_l, axis=1)
                )
                if swap < 0.6 * keep:
                    k[t, li], k[t, ri] = cur_r.copy(), cur_l.copy()
            new_l, new_r = k[t, li], k[t, ri]
            if np.isfinite(new_l).any():
                prev_l = np.where(np.isfinite(new_l), new_l, prev_l if prev_l is not None else new_l)
                prev_r = np.where(np.isfinite(new_r), new_r, prev_r if prev_r is not None else new_r)
    return k


def clean_keypoints(kpts: np.ndarray, scores: np.ndarray, fps: float) -> np.ndarray:
    k = kpts.copy()
    k[scores < MIN_SCORE] = np.nan
    k = fix_lr_swaps(k)
    return fill_gaps(k, max(1, round(0.08 * fps)))


def _mid(k: np.ndarray, a: str, b: str) -> np.ndarray:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([k[:, K[a]], k[:, K[b]]]), axis=0)


def world_track(points: np.ndarray, interframe: np.ndarray, ppm: np.ndarray) -> np.ndarray:
    """Integrate camera-compensated displacements of an image point into metres (x right, y down),
    starting at 0 at its first valid frame. Missing frames are bridged using the camera motion."""
    world = np.full(points.shape, np.nan)
    last = None
    acc = None
    for t in range(len(points)):
        if last is not None:
            acc = compose(acc, interframe[t])
        p = points[t]
        if not np.all(np.isfinite(p)):
            continue
        if last is None:
            world[t] = 0.0
        else:
            q = acc[:, :2] @ points[last] + acc[:, 2]
            world[t] = world[last] + (p - q) / ppm[t]
            if t - last > 1:
                w = (np.arange(last + 1, t) - last)[:, None] / (t - last)
                world[last + 1 : t] = world[last] * (1 - w) + world[t] * w
        last = t
        acc = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    return world


# ---------------------------------------------------------------- main analysis


def analyze_kinematics(pose: PoseData, info: VideoInfo, ctx: AnalysisContext) -> Kinematics:
    fps = info.fps
    t = info.timestamps
    n = len(t)
    notes: list[str] = []
    scores = pose.scores.copy()
    if ctx.trim:
        outside = np.ones(n, bool)
        outside[ctx.trim[0] : ctx.trim[1]] = False
        scores[outside] = 0

    k_clean = clean_keypoints(pose.keypoints, scores, fps)
    k_smooth = lowpass(k_clean, fps, _cap(FC_KEYPOINTS, fps))
    raw_for_scale = np.where((scores >= MIN_SCORE)[..., None], pose.keypoints, np.nan)
    scale = solve_scale(raw_for_scale, scores, fps, pose.camera_mode, ctx.athlete.height_m, ctx.calibration)
    notes += scale.warnings
    ppm = scale.ppm

    long_gap = max(2, round(0.6 * fps))
    hip_px = fill_gaps(_mid(k_clean, "left_hip", "right_hip"), long_gap)
    sho_px = fill_gaps(_mid(k_clean, "left_shoulder", "right_shoulder"), long_gap)
    torso_px = (hip_px + sho_px) / 2
    valid = np.all(np.isfinite(hip_px), axis=1)
    if valid.sum() < max(5, 0.3 * fps):
        raise RuntimeError("The athlete was tracked in too few frames to analyse.")
    coverage = valid.sum() / (n if not ctx.trim else ctx.trim[1] - ctx.trim[0])
    if coverage < 0.6:
        notes.append(f"Athlete tracked in only {coverage:.0%} of frames.")

    hip_w = world_track(hip_px, pose.interframe, ppm)
    torso_w = world_track(torso_px, pose.interframe, ppm)
    fin = np.flatnonzero(valid)
    direction = 1 if hip_w[fin[-1], 0] - hip_w[fin[0], 0] >= 0 else -1
    fwd_raw = direction * hip_w[:, 0]
    vert_raw = -hip_w[:, 1]
    torso_fwd = np.column_stack([direction * torso_w[:, 0], -torso_w[:, 1]])

    fwd_light = lowpass(fwd_raw, fps, _cap(FC_LIGHT, fps))
    torso_light = lowpass(torso_fwd, fps, _cap(FC_LIGHT, fps))
    start = detect_start(t, torso_light, fwd_light, fps, manual_frame=ctx.start_frame)

    # Distance origin (provisional, video scale).
    first = int(fin[0])
    origin_idx = start.onset_idx if start.onset_idx is not None else first
    origin = "first movement" if start.kind in ("rest", "manual") else "first tracked frame"
    s0 = fwd_light[origin_idx] if np.isfinite(fwd_light[origin_idx]) else fwd_light[first]

    def _px_line_to_fwd(x_px: float) -> float:
        hip_x0 = hip_px[first, 0]
        return direction * (x_px - hip_x0) / float(np.median(ppm[valid])) - s0

    lines = None
    if ctx.calibration and ctx.calibration.start_finish:
        if pose.camera_mode == "static":
            lines = (ctx.calibration.p1[0], ctx.calibration.p2[0])
        else:
            notes.append(
                "Start/finish lines from the two-point calibration are only used for static footage."
            )

    # Distances are measured from the start line. From a standing/crouch start the hip is behind the line.
    start_offset = 0.0
    if start.kind in ("rest", "manual") and lines is None and not (ctx.gates and ctx.gate_zero == "free"):
        if ctx.start_offset_m is not None:
            start_offset, offset_source = ctx.start_offset_m, "user"
        else:
            start_offset = estimate_start_offset(k_clean, hip_px, ppm, direction, start.onset_idx, fps)
            offset_source = "estimated from front foot / hands"
        s0 = s0 + start_offset
        origin = f"start line (hip {start_offset:.2f} m behind it at the start, {offset_source})"

    # Correction of the distance scale (photocells / known lines) on top of the pixel scale.
    rel_sigma = scale.rel_sigma
    s_prov_light = fwd_light - s0

    def mapping(s: np.ndarray) -> np.ndarray:
        return s

    gate_fit = fit_gates(t, s_prov_light, ctx.gates, ctx.gate_zero, start.onset_time) if ctx.gates else None
    if gate_fit is not None:
        notes += gate_fit.warnings
        if gate_fit.rows:
            w_g, w_s = 1 / gate_fit.rel_sigma**2, 1 / rel_sigma**2
            k_final = float(np.exp(np.log(gate_fit.k) * w_g / (w_g + w_s)))
            gate_fit.k = k_final
            rel_sigma = float(1 / np.sqrt(w_g + w_s))
            if gate_fit.mode == "free":
                origin = "photocell start line"
            gate_fit.rows = _gate_rows(t, gate_fit.true_distance(s_prov_light), gate_fit, ctx)
            knots = gate_knots(t, gate_fit.true_distance(s_prov_light), gate_fit) if ctx.trust_gates else None
            if ctx.trust_gates and knots is None:
                notes.append("Could not pin the curve to the gates (need >= 2 gates inside the clip).")

            def mapping(s: np.ndarray, _fit=gate_fit, _knots=knots) -> np.ndarray:
                true = _fit.true_distance(s)
                return apply_knots(true, _knots) if _knots is not None else true

            if knots is not None:
                gate_fit.rows = _gate_rows(t, mapping(s_prov_light), gate_fit, ctx)
    elif lines is not None:
        line0 = _px_line_to_fwd(lines[0])

        def mapping(s: np.ndarray, _l0=line0) -> np.ndarray:
            return s - _l0

        if start.kind == "flying":
            origin = "start line"

    distance = mapping(lowpass(fwd_raw, fps, _cap(FC_DETAIL, fps)) - s0)
    dist_trend = mapping(lowpass(fwd_raw, fps, _cap(FC_TREND, fps)) - s0)
    corr = _scale_factor(mapping)
    speed_detail = derivative(distance, t)
    speed = derivative(dist_trend, t)
    accel = derivative(lowpass(speed, fps, _cap(FC_TREND, fps)), t)
    hip_height = lowpass(vert_raw, fps, _cap(FC_DETAIL, fps)) * corr

    # Uncertainty bands.
    resid = fwd_raw - lowpass(fwd_raw, fps, _cap(FC_DETAIL, fps))
    sigma_pos = float(np.nanstd(resid)) * corr if np.isfinite(resid).sum() > 3 else 0.05
    noise_trend = sigma_pos * derivative_noise_gain(fps, _cap(FC_TREND, fps))
    speed_ci = Z95 * np.sqrt((speed * rel_sigma) ** 2 + noise_trend**2)

    angles = compute_angles(k_smooth, direction)
    kin = Kinematics(
        t=t, fps=fps, direction=direction, camera_mode=pose.camera_mode, valid=valid, keypoints=k_smooth,
        scores=scores, ppm=ppm / corr, distance=distance, speed=speed, speed_detail=speed_detail,
        accel=accel, speed_ci=speed_ci, hip_height=hip_height, angles=angles, start=start, scale=scale,
        rel_scale_sigma=rel_sigma, origin=origin, start_offset_m=round(float(start_offset), 3), gates=gate_fit,
        warnings=notes,
    )  # fmt: skip

    _timing(kin, ctx, lines, _px_line_to_fwd, mapping, torso_px, sigma_pos, hip_px)
    _steps(kin, k_smooth, hip_px, hip_w, ppm, start, mapping, s0)
    _profile(kin, ctx)
    _summary(kin, pose, info, coverage)
    return kin


def estimate_start_offset(
    k: np.ndarray, hip_px: np.ndarray, ppm: np.ndarray, direction: int, onset: int, fps: float
) -> float:
    """How far (m) the start line is ahead of the hip in the set position: the front-most toe, or the hands
    when they are on the ground (crouch / block start)."""
    a = max(0, onset - max(2, int(0.15 * fps)))
    seg = slice(a, onset + 1)
    fronts = []
    for side in ("left", "right"):
        for name in ("big_toe", "small_toe"):
            fronts.append(direction * (k[seg, K[f"{side}_{name}"], 0] - hip_px[seg, 0]))
        wrist = k[seg, K[f"{side}_wrist"]]
        knee_y = k[seg, K[f"{side}_knee"], 1]
        hands_down = wrist[:, 1] > knee_y  # image y grows downwards
        fronts.append(np.where(hands_down, direction * (wrist[:, 0] - hip_px[seg, 0]), np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        front_px = np.nanmedian(np.nanmax(np.vstack(fronts), axis=0))
    if not np.isfinite(front_px):
        return 0.0
    return float(np.clip(front_px / np.nanmedian(ppm[seg]), 0.0, 1.5))


def _scale_factor(mapping) -> float:
    """Local slope of the distance mapping (the scale correction factor)."""
    probe = mapping(np.array([0.0, 10.0]))
    return float((probe[1] - probe[0]) / 10.0)


def _gate_rows(t: np.ndarray, true: np.ndarray, fit: GateFit, ctx: AnalysisContext) -> list[dict]:
    rows = []
    for g in ctx.gates:
        if g.distance_m <= fit.d_anchor:
            video = g.time_s if g.distance_m == fit.d_anchor else None
        else:
            crossing = crossing_time(t, true, g.distance_m)
            video = None if crossing is None else crossing - fit.t_zero
        rows.append(
            {
                "distance_m": g.distance_m,
                "gate_time_s": g.time_s,
                "video_time_s": None if video is None else round(video, 4),
                "residual_ms": None if video is None else round((video - g.time_s) * 1000, 1),
            }
        )
    return rows


# ---------------------------------------------------------------- timing / splits


def _crossing_px(t: np.ndarray, x: np.ndarray, line: float, direction: int) -> float | None:
    return crossing_time(t, direction * x, direction * line)


def _timing(kin: Kinematics, ctx, lines, px_to_fwd, mapping, torso_px, sigma_pos, hip_px) -> None:
    t, fps = kin.t, kin.fps
    frame_sigma = (1 / fps) / np.sqrt(12)
    timing: dict = {"origin": kin.origin, "start_offset_m": kin.start_offset_m}
    t_start = kin.start.onset_time if kin.start.kind in ("rest", "manual") else None
    sigma_start = kin.start.sigma_s if t_start is not None else 0.0
    if kin.gates is not None and kin.gates.mode == "free" and kin.gates.rows:
        t_start = kin.gates.t_zero
        sigma_start = max(frame_sigma, kin.gates.t_zero_uncertainty_s)
    if lines is not None:
        cross0 = _crossing_px(t, torso_px[:, 0], lines[0], kin.direction)
        if t_start is None and cross0 is not None:
            t_start, sigma_start = cross0, frame_sigma
            timing["start_line_crossing_s"] = round(cross0, 4)
    t_finish, finish_dist = None, None
    if lines is not None:
        t_finish = _crossing_px(t, torso_px[:, 0], lines[1], kin.direction)
        finish_dist = float(ctx.calibration.distance_m) if t_start is not None else None
    elif ctx.distance_m and t_start is None:
        kin.warnings.append(
            f"A {ctx.distance_m:g} m rep distance was given, but the clip has no start reference (no start "
            "from rest was seen). Set the first-movement frame, photocells or start/finish lines to time it."
        )
    elif ctx.distance_m:
        t_finish = crossing_time(t, kin.distance, ctx.distance_m)
        finish_dist = ctx.distance_m
        if t_finish is None:
            reached = float(np.nanmax(kin.distance))
            kin.warnings.append(
                f"The clip ends at about {reached:.1f} m, before the {ctx.distance_m:g} m finish."
            )
    timing["start_time_s"] = None if t_start is None else round(t_start, 4)
    timing["finish_time_s"] = None if t_finish is None else round(t_finish, 4)
    if t_start is not None and t_finish is not None:
        idx = min(int(np.searchsorted(t, t_finish)), len(t) - 1)
        v_finish = max(float(np.nan_to_num(kin.speed[idx], nan=1.0)), 0.5)
        sigma_finish = np.hypot(frame_sigma, sigma_pos / v_finish)
        sigma_scale = (finish_dist or 0) * kin.rel_scale_sigma / v_finish if lines is None else 0.0
        total_sigma = float(np.sqrt(sigma_start**2 + sigma_finish**2 + sigma_scale**2))
        timing["total_time_s"] = round(t_finish - t_start, 3)
        timing["total_time_ci95_s"] = round(Z95 * total_sigma, 3)
        timing["distance_m"] = finish_dist
    kin.timing = timing

    if t_start is not None or kin.origin != "first tracked frame":
        t0 = t_start if t_start is not None else float(t[np.flatnonzero(kin.valid)[0]])
    else:
        t0 = float(t[np.flatnonzero(kin.valid)[0]])
        timing["note"] = (
            "Flying clip without a start reference: distances/times are from the first tracked frame."
        )
    max_d = float(np.nanmax(kin.distance))
    end = min(max_d, ctx.distance_m or max_d)
    marks = list(np.arange(SPLIT_EVERY_M, end + 1e-6, SPLIT_EVERY_M))
    for g in ctx.gates:
        if 0 < g.distance_m <= max_d and g.distance_m not in marks:
            marks.append(g.distance_m)
    prev_t, prev_d = t0, 0.0
    for d in sorted(marks):
        tc = crossing_time(t, kin.distance, d)
        if tc is None:
            continue
        kin.splits.append(
            {
                "distance_m": round(float(d), 2),
                "time_s": round(tc - t0, 3),
                "segment_time_s": round(tc - prev_t, 3),
                "segment_speed_ms": round((d - prev_d) / (tc - prev_t), 2) if tc > prev_t else None,
            }
        )
        prev_t, prev_d = tc, d


# ---------------------------------------------------------------- steps


def _phase(kin: Kinematics, idx: int, distance: float) -> str:
    if kin.start.kind in ("rest", "manual"):
        return "acceleration" if distance < 10 else "transition" if distance < 30 else "max_velocity"
    a = kin.accel[idx]
    if not np.isfinite(a):
        return "unknown"
    return "acceleration" if a > 2.0 else "transition" if a > 0.5 else "max_velocity"


def _steps(kin, k, hip_px, hip_w_raw, ppm, start, mapping, s0) -> None:
    fps, t = kin.fps, kin.t
    d = kin.direction
    # Foot points in the same camera-compensated world frame as the hip (x forward, y up).
    hip_fwd = d * hip_w_raw[:, 0]
    hip_up = -hip_w_raw[:, 1]
    corr = _scale_factor(mapping)
    foot_x, foot_low, conf = {}, {}, {}
    for side in ("left", "right"):
        pts = [K[f"{side}_heel"], K[f"{side}_big_toe"], K[f"{side}_small_toe"]]
        rel = k[:, pts] - hip_px[:, None, :]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            low_rel = -np.nanmax(rel[:, :, 1], axis=1) / ppm
            toe_x = np.nanmean(rel[:, 1:, 0], axis=1) / ppm
        fx = mapping(hip_fwd + d * toe_x - s0)
        foot_x[side] = lowpass(fill_gaps(fx, max(1, round(0.03 * fps))), fps, _cap(FC_FOOT, fps))
        fl = (hip_up + low_rel) * corr
        foot_low[side] = lowpass(fill_gaps(fl, max(1, round(0.03 * fps))), fps, _cap(FC_KEYPOINTS, fps))
        conf[side] = kin.scores[:, pts + [K[f"{side}_knee"], K[f"{side}_ankle"]]].mean(axis=1)
    start_idx = start.onset_idx if start.kind in ("rest", "manual") and start.onset_idx else 0
    contacts: list[Contact] = detect_contacts(foot_x, foot_low, kin.speed, fps, start_idx)
    gct_ok = fps >= 50
    if not gct_ok:
        kin.warnings.append(f"Ground contact/flight times are not reported at {fps:.0f} fps.")

    for i, c in enumerate(contacts):
        td, to = c.td_idx, min(c.to_idx, len(t) - 1)
        nxt = contacts[i + 1] if i + 1 < len(contacts) else None
        other = "right" if c.side == "left" else "left"
        d_td = float(kin.distance[td]) if np.isfinite(kin.distance[td]) else np.nan
        step = Step(
            index=i, side=c.side, td_frame=td, to_frame=to, td_time=round(float(t[td]), 4),
            distance_m=round(d_td, 2), phase=_phase(kin, td, d_td), partial=c.partial,
            confidence=round(float(np.nanmean(conf[c.side][td:to + 1])), 3),
        )  # fmt: skip
        if gct_ok and not c.partial:
            step.gct_s = round(float(t[to] - t[td]), 4)
        tdd = foot_x[c.side][td] - kin.distance[td]
        step.touchdown_dist_m = None if not np.isfinite(tdd) else round(float(tdd), 3)
        for attr, key, at in (
            ("trunk_lean_td", "trunk_lean", td),
            ("shin_td", f"shin_{c.side}", td),
            ("knee_flexion_td", f"knee_flexion_{c.side}", td),
            ("thigh_sep_to", "thigh_separation", to),
        ):
            val = kin.angles[key][at]
            setattr(step, attr, None if not np.isfinite(val) else round(float(val), 1))
        if nxt is not None and nxt.td_idx - to < 0.5 * fps:
            step.step_time_s = round(float(t[nxt.td_idx] - t[td]), 4)
            if step.step_time_s > 0:
                step.step_freq_hz = round(1 / step.step_time_s, 2)
            if gct_ok and not c.partial:
                step.flight_s = round(float(t[nxt.td_idx] - t[to]), 4)
            if np.isfinite(nxt.foot_x) and np.isfinite(c.foot_x):
                step.step_length_m = round(nxt.foot_x - c.foot_x, 3)
            swing = kin.angles[f"thigh_{other}"][td : nxt.td_idx + 1]
            if np.isfinite(swing).any():
                step.max_swing_thigh = round(float(np.nanmax(swing)), 1)
            hh = kin.hip_height[td : nxt.td_idx + 1]
            if np.isfinite(hh).any():
                step.hip_vertical_range_m = round(float(np.nanmax(hh) - np.nanmin(hh)), 3)
            sp = kin.speed[td : nxt.td_idx + 1]
            if np.isfinite(sp).any():
                step.speed_ms = round(float(np.nanmean(sp)), 2)
        kin.steps.append(step)


# ---------------------------------------------------------------- velocity profile


def _monoexp(t, vmax, tau):
    return vmax * (1 - np.exp(-t / tau))


def _profile(kin: Kinematics, ctx: AnalysisContext) -> None:
    if kin.start.kind not in ("rest", "manual"):
        return
    if ctx.resisted:
        kin.profile = {"note": "Resisted sprint - force-velocity profile not computed."}
        return
    i0 = kin.start.onset_idx
    sel = np.arange(i0, len(kin.t))
    sel = sel[np.isfinite(kin.speed[sel])]
    if len(sel) < 5 or kin.t[sel[-1]] - kin.t[i0] < 1.0:
        kin.profile = {"note": "Too little of the acceleration is visible to fit a velocity profile."}
        return
    tt = kin.t[sel] - kin.t[i0]
    vv = kin.speed[sel]
    peak = int(np.argmax(vv))
    tt, vv = tt[: peak + 1], vv[: peak + 1]
    try:
        (vmax, tau), _ = curve_fit(_monoexp, tt, vv, p0=(max(vv.max(), 3), 1.0), bounds=([1, 0.2], [13, 4]))
    except (RuntimeError, ValueError):
        kin.profile = {"note": "Velocity profile fit failed."}
        return
    mass = ctx.athlete.mass_kg or 75.0
    height = kin.scale.height_m
    area = 0.2025 * height**0.725 * mass**0.425 * 0.266
    k_air = 0.5 * 1.204 * area * 0.9
    tm = np.linspace(0, -tau * np.log(0.05), 200)
    vm = _monoexp(tm, vmax, tau)
    am = vmax / tau * np.exp(-tm / tau)
    f_rel = am + k_air * vm**2 / mass
    slope, f0 = np.polyfit(vm, f_rel, 1)
    v0 = -f0 / slope
    kin.profile = {
        "vmax_fit_ms": round(float(vmax), 2),
        "tau_s": round(float(tau), 3),
        "max_accel_ms2": round(float(vmax / tau), 2),
        "F0_N_per_kg": round(float(f0), 2),
        "V0_ms": round(float(v0), 2),
        "Pmax_W_per_kg": round(float(f0 * v0 / 4), 2),
        "fv_slope": round(float(slope), 3),
        "mass_assumed": ctx.athlete.mass_kg is None,
        "extrapolated": bool(vv.max() < 0.9 * vmax),
    }
    if kin.profile["extrapolated"]:
        kin.profile["note"] = "Top speed was not reached in the clip; vmax and V0 are extrapolated."


# ---------------------------------------------------------------- summary


def _summary(kin: Kinematics, pose: PoseData, info: VideoInfo, coverage: float) -> None:
    v = kin.speed
    ok = np.isfinite(v)
    i_max = int(np.nanargmax(np.where(ok, v, -np.inf)))
    heights = (pose.boxes[:, 3] - pose.boxes[:, 1])[kin.valid]
    athlete_px = float(np.nanmedian(heights)) if np.isfinite(heights).any() else 0.0
    full = [s for s in kin.steps if s.gct_s is not None]
    kin.summary = {
        "top_speed_ms": round(float(v[i_max]), 2),
        "top_speed_kmh": round(float(v[i_max]) * 3.6, 1),
        "top_speed_ci95_ms": round(float(kin.speed_ci[i_max]), 2),
        "top_speed_time_s": round(float(kin.t[i_max]), 3),
        "top_speed_distance_m": round(float(kin.distance[i_max]), 1),
        "distance_tracked_m": round(float(np.nanmax(kin.distance) - np.nanmin(kin.distance)), 1),
        "n_steps": len(kin.steps),
        "mean_gct_s": round(float(np.mean([s.gct_s for s in full])), 3) if full else None,
        "athlete_height_px": round(athlete_px),
        "tracking_coverage": round(coverage, 3),
        "direction": "left-to-right" if kin.direction > 0 else "right-to-left",
    }
    if athlete_px and athlete_px < 150:
        kin.warnings.append(
            f"The athlete is only ~{athlete_px:.0f} px tall - joint angles are noisy. Film closer or zoom in."
        )


def step_dicts(kin: Kinematics) -> list[dict]:
    return [asdict(s) for s in kin.steps]
