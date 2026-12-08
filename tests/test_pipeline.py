"""End-to-end pipeline tests on synthetic videos with known ground truth."""

import json

import numpy as np
import pytest
from synth import FakeBackend, Gait, Scene

from sprintkit.context import AnalysisContext, AthleteProfile, Gate, TwoPointCalibration
from sprintkit.pipeline import run_analysis
from sprintkit.render.overlay import RenderOptions

NO_VIDEO = RenderOptions(realtime=False, slowmo=False)
# In the synthetic set position the front toe is 0.25 m ahead of the hip: the start line.
LINE_AHEAD = 0.25


def _run(tmp_path, scene: Scene, ctx: AnalysisContext, render=NO_VIDEO, name="clip"):
    clip = tmp_path / f"{name}.mp4"
    kp = scene.render(clip)
    backend = FakeBackend(kp)
    result = run_analysis(
        clip, ctx, tmp_path / f"{name}_out", backend=backend, render=render, use_cache=False
    )
    return result


def _truth_time(gait: Gait, distance: float) -> float:
    """Time from first movement until the hip is `distance` metres past the start line."""
    t = np.linspace(0, 10, 200001)
    return float(t[np.searchsorted(gait.s(t), distance + LINE_AHEAD)] - gait.t_rest)


def _check_kinematics(result, scene: Scene, speed_tol=0.05):
    kin, gait = result.kin, scene.gait
    t = kin.t
    # Start (first movement) within ~2 frames.
    assert kin.start.kind == "rest"
    assert kin.start.onset_time == pytest.approx(gait.t_rest, abs=2.5 / scene.fps)
    # Speed curve after the first 0.6 s of running (the trend filter smooths the initial jerk).
    sel = (t > gait.t_rest + 0.6) & (t < t[-1] - 0.25) & np.isfinite(kin.speed)
    err = np.abs(kin.speed[sel] - gait.v(t[sel])) / gait.v(t[sel])
    assert np.median(err) < speed_tol
    # Distance from the start.
    i = int(np.flatnonzero(sel)[-1])
    assert kin.start_offset_m == pytest.approx(LINE_AHEAD, abs=0.03)
    assert kin.distance[i] == pytest.approx(gait.s(t[i : i + 1])[0] - LINE_AHEAD, rel=0.04)
    # Steps: step length and contact time of complete contacts.
    steps = [s for s in kin.steps if not s.partial and s.step_length_m]
    assert len(steps) >= 3
    assert np.median([s.step_length_m for s in steps]) == pytest.approx(gait.step_len, rel=0.08)


def test_static_camera_with_known_height(tmp_path):
    scene = Scene()
    ctx = AnalysisContext(distance_m=5.0, athlete=AthleteProfile(height_m=1.8))
    result = _run(tmp_path, scene, ctx, render=RenderOptions(realtime=True, slowmo=True))
    assert result.pose.camera_mode == "static"
    _check_kinematics(result, scene)
    tm = result.kin.timing
    truth = _truth_time(scene.gait, 5.0)
    assert tm["total_time_s"] == pytest.approx(truth, abs=0.03)
    assert tm["total_time_ci95_s"] > 0
    # Contact times of complete contacts vs. truth (gct = contact_frac * L / v).
    gait = scene.gait
    full = [s for s in result.kin.steps if s.gct_s and not s.partial]
    assert full
    truth_gct = [gait.contact_frac * gait.step_len / gait.v(np.array([s.td_time]))[0] for s in full]
    errors = [s.gct_s - g for s, g in zip(full, truth_gct, strict=True)]
    assert np.median(np.abs(errors)) < 2.5 / scene.fps, errors
    # Outputs.
    for key in ("metrics", "timeseries", "steps", "report", "annotated_realtime", "annotated_slowmo"):
        assert (result.out_dir / result.outputs[key].split("/")[-1].split("\\")[-1]).exists(), key
    metrics = json.loads((result.out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["summary"]["n_steps"] == len(result.kin.steps)
    assert "<html" in (result.out_dir / "report.html").read_text(encoding="utf-8")[:200].lower()


def test_panning_camera_is_compensated(tmp_path):
    scene = Scene(panning=True, duration=2.4)
    ctx = AnalysisContext(athlete=AthleteProfile(height_m=1.8))
    result = _run(tmp_path, scene, ctx, name="pan")
    assert result.pose.camera_mode == "panning"
    _check_kinematics(result, scene, speed_tol=0.07)


def test_photocells_correct_wrong_height(tmp_path):
    scene = Scene()
    gait = scene.gait
    # Height deliberately 11 % too low: without gates, video distances would be ~11 % too short.
    gates = [Gate(distance_m=d, time_s=round(_truth_time(gait, d), 3)) for d in (2.0, 4.0, 6.0)]
    ctx = AnalysisContext(athlete=AthleteProfile(height_m=1.6), gates=gates)
    result = _run(tmp_path, scene, ctx, name="gates")
    rows = result.kin.gates.rows
    assert result.kin.gates.k == pytest.approx(1.8 / 1.6, rel=0.03)
    assert all(abs(r["residual_ms"]) < 25 for r in rows if r["residual_ms"] is not None)
    t = result.kin.t
    i = int(np.flatnonzero(np.isfinite(result.kin.distance))[-1]) - 30
    assert result.kin.distance[i] == pytest.approx(gait.s(t[i : i + 1])[0] - LINE_AHEAD, rel=0.03)


def test_cached_pose_is_reused(tmp_path):
    scene = Scene(duration=1.6)
    clip = tmp_path / "c.mp4"
    kp = scene.render(clip)
    ctx = AnalysisContext()
    run_analysis(clip, ctx, tmp_path / "o", backend=FakeBackend(kp), render=NO_VIDEO)
    second = FakeBackend(kp)
    run_analysis(
        clip, ctx.model_copy(update={"distance_m": 3.0}), tmp_path / "o", backend=second, render=NO_VIDEO
    )
    assert second.calls == 0


def test_static_start_finish_lines(tmp_path):
    scene = Scene()
    gait = scene.gait
    # Start line 1 m and finish line 6 m from the start position, clicked on the image.
    x1, x2 = scene.x0_px + 1.0 * scene.ppm, scene.x0_px + 6.0 * scene.ppm
    calib = TwoPointCalibration(p1=(x1, 300), p2=(x2, 300), distance_m=5.0, start_finish=True)
    result = _run(tmp_path, scene, AnalysisContext(calibration=calib), name="lines")
    tm = result.kin.timing
    # Timed from first movement (start from rest) to the torso crossing the finish line.
    # Torso = mid hip/shoulder, ahead of the hip by about half the trunk lean.
    assert tm["distance_m"] == 5.0
    assert tm["total_time_s"] == pytest.approx(_truth_time(gait, 6.0 - LINE_AHEAD), abs=0.06)
    assert result.kin.scale.sources[-1].name == "two_point"
    assert result.kin.scale.sources[-1].factor == pytest.approx(1.0, rel=0.05)


def test_low_frame_rate_disables_contact_times(tmp_path):
    scene = Scene(fps=30.0, duration=2.4)
    result = _run(tmp_path, scene, AnalysisContext(athlete=AthleteProfile(height_m=1.8)), name="fps30")
    assert result.info.fps == pytest.approx(30, rel=1e-3)
    assert all(s.gct_s is None for s in result.kin.steps)
    assert any("not reported at 30 fps" in w for w in result.kin.warnings)
    sel = (result.kin.t > 1.2) & (result.kin.t < 2.1)
    err = np.abs(result.kin.speed[sel] - scene.gait.v(result.kin.t[sel])) / scene.gait.v(result.kin.t[sel])
    assert np.median(err) < 0.08


def test_trusted_gates_keep_start_line_offset(tmp_path):
    scene = Scene()
    gait = scene.gait
    gates = [
        Gate(distance_m=d, time_s=round(_truth_time(gait, d), 4) if d else 0.0) for d in (0.0, 2.0, 4.0, 6.0)
    ]
    ctx = AnalysisContext(athlete=AthleteProfile(height_m=1.8), gates=gates, trust_gates=True)
    result = _run(tmp_path, scene, ctx, name="trust")
    kin = result.kin
    # At first movement the hip is still behind the start line.
    assert kin.distance[kin.start.onset_idx] == pytest.approx(-LINE_AHEAD, abs=0.05)
    split2 = next(sp for sp in kin.splits if sp["distance_m"] == 2.0)
    assert split2["time_s"] == pytest.approx(_truth_time(gait, 2.0), abs=0.02)
