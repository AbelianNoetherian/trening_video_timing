"""Data export: metrics.json, timeseries.csv, steps.csv."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sprintkit.kinematics.analysis import Kinematics


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(_clean(data), indent=2), encoding="utf-8")


TIMESERIES_ANGLES = [
    "trunk_lean", "thigh_left", "thigh_right", "shin_left", "shin_right", "knee_flexion_left",
    "knee_flexion_right", "hip_flexion_left", "hip_flexion_right", "ankle_left", "ankle_right",
    "elbow_left", "elbow_right", "thigh_separation",
]  # fmt: skip


def write_timeseries(path: Path, kin: Kinematics) -> None:
    contact = {i: s.side for s in kin.steps for i in range(s.td_frame, s.to_frame)}
    cols = ["frame", "time_s", "tracked", "distance_m", "speed_ms", "speed_ci95_ms", "speed_detail_ms",
            "accel_ms2", "hip_height_m", "contact"] + TIMESERIES_ANGLES  # fmt: skip
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(len(kin.t)):
            if not kin.valid[i]:
                continue
            row = [i, kin.t[i], 1, kin.distance[i], kin.speed[i], kin.speed_ci[i], kin.speed_detail[i],
                   kin.accel[i], kin.hip_height[i], contact.get(i, "")]  # fmt: skip
            row += [kin.angles[a][i] for a in TIMESERIES_ANGLES]
            w.writerow(["" if isinstance(v, float) and not np.isfinite(v) else
                        (round(float(v), 4) if isinstance(v, float | np.floating) else v) for v in row])  # fmt: skip


def write_steps(path: Path, kin: Kinematics) -> None:
    rows = [asdict(s) for s in kin.steps]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
