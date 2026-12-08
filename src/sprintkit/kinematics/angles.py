"""Sagittal-plane joint and segment angles in degrees.

Coordinates are converted to an athlete frame: X points in the running direction, Y points up.
Segment angles are measured from vertical; positive means the distal point is ahead (forward).
"""

from __future__ import annotations

import numpy as np

from sprintkit.pose.skeleton import K


def athlete_frame(kpts: np.ndarray, direction: int) -> np.ndarray:
    out = kpts.copy()
    out[..., 0] *= direction
    out[..., 1] *= -1
    return out


def _mid(p: np.ndarray, a: str, b: str) -> np.ndarray:
    return (p[:, K[a]] + p[:, K[b]]) / 2


def _from_vertical_down(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    d = bottom - top
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


def _interior(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def compute_angles(kpts: np.ndarray, direction: int) -> dict[str, np.ndarray]:
    """kpts: (T, 26, 2) image pixels. Returns per-frame angle series."""
    p = athlete_frame(kpts, direction)
    hip = _mid(p, "left_hip", "right_hip")
    sho = _mid(p, "left_shoulder", "right_shoulder")
    trunk = sho - hip
    out = {"trunk_lean": np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1]))}
    for side in ("left", "right"):
        h, k, a = p[:, K[f"{side}_hip"]], p[:, K[f"{side}_knee"]], p[:, K[f"{side}_ankle"]]
        toe, s = p[:, K[f"{side}_big_toe"]], p[:, K[f"{side}_shoulder"]]
        e, w = p[:, K[f"{side}_elbow"]], p[:, K[f"{side}_wrist"]]
        out[f"thigh_{side}"] = _from_vertical_down(h, k)
        out[f"shin_{side}"] = _from_vertical_down(k, a)
        out[f"knee_flexion_{side}"] = 180 - _interior(h, k, a)
        out[f"hip_flexion_{side}"] = 180 - _interior(hip + trunk, h, k)
        out[f"ankle_{side}"] = _interior(k, a, toe)
        out[f"elbow_{side}"] = _interior(s, e, w)
        out[f"upper_arm_{side}"] = _from_vertical_down(s, e)
    out["thigh_separation"] = np.abs(out["thigh_left"] - out["thigh_right"])
    return out


ANGLE_LABELS = {
    "trunk_lean": "Trunk lean (deg, + forward)",
    "thigh": "Thigh angle from vertical (deg, + forward)",
    "shin": "Shin angle from vertical (deg, + ankle ahead of knee)",
    "knee_flexion": "Knee flexion (deg, 0 = straight)",
    "hip_flexion": "Hip flexion (deg, trunk-thigh)",
    "ankle": "Ankle angle (deg, knee-ankle-toe)",
    "elbow": "Elbow angle (deg, interior)",
    "upper_arm": "Upper arm from vertical (deg, + forward)",
    "thigh_separation": "Thigh separation (deg)",
}
