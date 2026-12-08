"""Unit tests for the individual algorithms."""

import numpy as np
import pytest

from sprintkit.calibration.gates import fit_gates
from sprintkit.context import AnalysisContext, Gate, parse_gates
from sprintkit.events.contacts import detect_contacts
from sprintkit.kinematics.signal import crossing_time, derivative, fill_gaps, lowpass
from sprintkit.pose.tracking import Track, merge_fragments, select_athlete, track_detections


def test_signal_helpers():
    x = np.arange(20, dtype=float)
    x[5:8] = np.nan
    x[15:] = np.nan
    filled = fill_gaps(x, max_gap=3)
    assert filled[6] == 6 and np.isnan(filled[16])  # interior gap filled, trailing gap kept
    t = np.arange(400) / 200
    pos = 3.0 * t + 1
    assert np.allclose(lowpass(pos, 200, 5)[20:-20], pos[20:-20], atol=1e-3)
    assert np.allclose(derivative(pos, t), 3.0)
    assert crossing_time(t, pos, 2.5) == pytest.approx(0.5)


def test_gates_free_offset_and_scale():
    t = np.arange(0, 5, 1 / 120)
    tt = np.clip(t - 1, 0, None)
    true = 9 * (tt - 1.2 * (1 - np.exp(-tt / 1.2)))  # accelerating sprint starting at t = 1 s
    video = true * 0.9  # video scale 10 % short
    # Photocells started by a beam at 5 m: time 0 = crossing 5 m.
    run = t > 1

    def t_at(d):
        return float(np.interp(d, true[run], t[run]))

    t5 = t_at(5)
    gates = [Gate(distance_m=d, time_s=round(t_at(d) - t5, 4)) for d in (5, 10, 15, 20)]
    fit = fit_gates(t, video, gates, "free", None)
    assert fit.k == pytest.approx(1 / 0.9, rel=0.01)
    assert fit.t_zero == pytest.approx(t5, abs=1.5 / 120)
    assert all(abs(r["residual_ms"]) < 15 for r in fit.rows if r["residual_ms"] is not None)
    assert fit.rows[0]["video_time_s"] == gates[0].time_s  # anchor gate, no fake residual

    constant = np.where(t > 1, 7 * (t - 1), 0.0) * 0.9
    flat = fit_gates(
        t, constant, [Gate(distance_m=d, time_s=(d - 5) / 7) for d in (5, 10, 15, 20)], "free", None
    )
    assert flat.k == pytest.approx(1 / 0.9, rel=0.01)
    assert any("poorly determined" in w for w in flat.warnings)


def test_gate_parsing_and_validation():
    assert [g.distance_m for g in parse_gates("0:0, 10:1.9; 20:3.0")] == [0, 10, 20]
    with pytest.raises(ValueError):
        AnalysisContext(gates=[Gate(distance_m=10, time_s=1), Gate(distance_m=5, time_s=2)])


def test_contacts_alternate_and_ignore_swing():
    fps = 200
    t = np.arange(0, 1.2, 1 / fps)
    hip_speed = np.full_like(t, 8.0)
    foot_x, foot_low = {}, {}
    truth = []
    for side, phase in (("left", 0.0), ("right", 0.15)):
        x = np.zeros_like(t)
        low = np.zeros_like(t)
        for i, tt in enumerate(t):
            u = ((tt - phase) % 0.3) / 0.3  # 0.3 s stride per foot, contact = first 0.1 s
            cycle = np.floor((tt - phase) / 0.3)
            if u < 1 / 3:
                x[i] = 8 * (cycle * 0.3 + phase)
                low[i] = 0.0
            else:
                w = (u - 1 / 3) / (2 / 3)
                x[i] = 8 * (cycle * 0.3 + phase) + w * 8 * 0.3
                low[i] = 0.3 * np.sin(np.pi * w)
        foot_x[side], foot_low[side] = x, low
        truth += [(side, c) for c in np.arange(phase, 1.2, 0.3)]
    contacts = detect_contacts(foot_x, foot_low, hip_speed, fps)
    full = [c for c in contacts if not c.partial]
    assert len(full) >= 5
    assert all(c.side in ("left", "right") for c in contacts)
    assert {c.side for c in full} == {"left", "right"}
    for c in full:
        assert (c.to_idx - c.td_idx) / fps == pytest.approx(0.1, abs=0.015)


def _box(x, y=100, w=40, h=100, s=0.9):
    return np.array([x, y, x + w, y + h, s], float)


def test_tracking_selects_runner_over_bystander_and_merges_gaps():
    dets = {}
    for f in range(0, 120):
        boxes = [_box(500)]  # bystander standing still
        if not 40 <= f < 55:  # runner missed for 15 frames (occlusion)
            boxes.append(_box(20 + 6 * f))
        dets[f] = np.array(boxes)
    tracks = track_detections(dets, max_gap_frames=30)
    athlete = select_athlete(tracks, None, max_gap_frames=30)
    assert athlete.boxes[0][0] == pytest.approx(20)
    assert athlete.frames[0] == 0 and athlete.frames[-1] == 119
    hinted = select_athlete(tracks, None, 30, hint=(10, 520, 150))
    assert hinted.boxes[0][0] == pytest.approx(500)


def test_merge_overlapping_fragment():
    a = Track(0, list(range(0, 20)), [_box(10 + 5 * f) for f in range(0, 20)])
    b = Track(1, list(range(15, 40)), [_box(10 + 5 * f + 2) for f in range(15, 40)])
    merged = merge_fragments(a, [a, b], max_gap_frames=10)
    assert merged.frames == list(range(0, 40))


def test_contacts_get_sides_when_feet_are_indistinguishable():
    fps = 200
    t = np.arange(0, 1.0, 1 / fps)
    u = (t % 0.15) / 0.15
    low = np.where(u < 0.4, 0.0, 0.3 * np.sin(np.pi * (u - 0.4) / 0.6))
    x = np.cumsum(np.where(u < 0.4, 0.0, 8.0 / fps / 0.6))
    # Pose put both legs on the same foot: identical signals, so no contact has a clear side.
    contacts = detect_contacts({"left": x, "right": x.copy()}, {"left": low, "right": low.copy()},
                               np.full_like(t, 8.0), fps)  # fmt: skip
    assert len(contacts) >= 4
    assert [c.side for c in contacts[:4]] == ["left", "right", "left", "right"]
