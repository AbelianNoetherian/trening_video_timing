"""Halpe26 keypoint layout (RTMPose body7-halpe26 models)."""

from __future__ import annotations

NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe", "left_heel", "right_heel",
]  # fmt: skip
K = {name: i for i, name in enumerate(NAMES)}
N_KPTS = len(NAMES)

# (left, right) index pairs, used to repair left/right label swaps.
LR_PAIRS = [
    (K["left_eye"], K["right_eye"]), (K["left_ear"], K["right_ear"]),
    (K["left_shoulder"], K["right_shoulder"]), (K["left_elbow"], K["right_elbow"]),
    (K["left_wrist"], K["right_wrist"]), (K["left_hip"], K["right_hip"]),
    (K["left_knee"], K["right_knee"]), (K["left_ankle"], K["right_ankle"]),
    (K["left_big_toe"], K["right_big_toe"]), (K["left_small_toe"], K["right_small_toe"]),
    (K["left_heel"], K["right_heel"]),
]  # fmt: skip
LEG_PAIRS = [(K[f"left_{p}"], K[f"right_{p}"]) for p in ("knee", "ankle", "big_toe", "small_toe", "heel")]
ARM_PAIRS = [(K[f"left_{p}"], K[f"right_{p}"]) for p in ("elbow", "wrist")]

EDGES = [
    ("left_ankle", "left_knee"), ("left_knee", "left_hip"), ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"), ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("neck", "head"), ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"),
    ("left_heel", "left_big_toe"), ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"),
    ("right_heel", "right_big_toe"),
]  # fmt: skip
EDGE_IDX = [(K[a], K[b]) for a, b in EDGES]


def side_of(index: int) -> str:
    name = NAMES[index]
    return "left" if name.startswith("left") else "right" if name.startswith("right") else "center"
