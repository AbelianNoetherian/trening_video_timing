"""Synthetic sprint videos with exactly known kinematics, plus a fake pose backend that 'sees' them.

The athlete is drawn as a white box over a textured background (so detection, decoding, encoding and
camera-motion estimation run on real pixels); the fake backend finds the box by thresholding and returns
analytically generated keypoints for the current frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from sprintkit.pose.skeleton import N_KPTS, K

H = 1.80
THIGH, SHANK, TRUNK = 0.245 * H, 0.246 * H, 0.288 * H
ANKLE_H = 0.07
HIP_Y = 0.90


def write_video(
    path: Path,
    frames: list[np.ndarray],
    fps: float,
    pts_fps: float | None = None,
    capture_fps_tag: float | None = None,
) -> None:
    """Write BGR frames. `pts_fps` sets the playback timestamps (e.g. 30 for baked slow motion)."""
    container = av.open(str(path), "w", options={"movflags": "use_metadata_tags"})
    if capture_fps_tag:
        container.metadata["com.android.capture.fps"] = f"{capture_fps_tag:.6f}"
    rate = Fraction(pts_fps or fps).limit_denominator(1001)
    try:
        stream = container.add_stream("libx264", rate=rate)
        stream.options = {"crf": "12", "preset": "ultrafast"}
    except Exception:  # noqa: BLE001 - FFmpeg build without x264
        stream = container.add_stream("mpeg4", rate=rate)
        stream.bit_rate = 20_000_000
    stream.height, stream.width = frames[0].shape[:2]
    stream.pix_fmt = "yuv420p"
    for img in frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


@dataclass
class Gait:
    vmax: float = 9.0
    tau: float = 0.9
    t_rest: float = 0.5
    step_len: float = 1.8
    contact_frac: float = 0.35
    td_ahead: float = 0.25

    def s(self, t: np.ndarray) -> np.ndarray:
        tt = np.clip(t - self.t_rest, 0, None)
        return self.vmax * (tt - self.tau * (1 - np.exp(-tt / self.tau)))

    def v(self, t: np.ndarray) -> np.ndarray:
        tt = np.clip(t - self.t_rest, 0, None)
        return self.vmax * (1 - np.exp(-tt / self.tau))

    def foot_pos(self, k: int) -> float:
        return -0.3 if k == -1 else 0.1 if k == 0 else k * self.step_len + self.td_ahead

    def toe_off(self, k: int) -> float:
        return 0.0 if k == -1 else k * self.step_len + self.contact_frac * self.step_len

    def foot(self, s: float, side: int) -> tuple[float, float]:
        """World (x, ankle height) of foot `side` (0 = left: steps 0, 2, 4...; 1 = right: -1, 1, 3...)."""
        j = int(np.floor(s / self.step_len)) if s > 0 else 0
        # Most recent contact index of this foot that has started.
        k = j if j % 2 == side else j - 1
        if k == -1 and side == 0:
            k = 0
        if s <= self.toe_off(k) or (k == -1 and s <= 0):
            return self.foot_pos(k), ANKLE_H
        nxt = k + 2
        start, end = self.toe_off(k), nxt * self.step_len
        w = np.clip((s - start) / (end - start), 0, 1)
        return self.foot_pos(k) + w * (self.foot_pos(nxt) - self.foot_pos(k)), ANKLE_H + 0.35 * np.sin(
            np.pi * w
        )

    def contacts(self, s_end: float) -> list[tuple[int, float, float]]:
        """(side, s_touchdown, s_toeoff) of complete contacts after the start."""
        out = []
        k = 1
        while k * self.step_len < s_end:
            out.append((k % 2, k * self.step_len, self.toe_off(k)))
            k += 1
        return out


def _knee(hip: np.ndarray, ankle: np.ndarray) -> np.ndarray:
    d = ankle - hip
    dist = min(np.linalg.norm(d), THIGH + SHANK - 1e-6)
    a = (THIGH**2 - SHANK**2 + dist**2) / (2 * dist)
    hgt = np.sqrt(max(THIGH**2 - a**2, 0))
    u = d / np.linalg.norm(d)
    perp = np.array([u[1], -u[0]])  # forward bend (x forward, y up)
    if perp[0] < 0:
        perp = -perp
    return hip + a * u + hgt * perp


def skeleton(gait: Gait, t: float) -> np.ndarray:
    """(26, 2) world keypoints in metres (x forward from the start position, y up)."""
    s = float(gait.s(np.array([t]))[0])
    u = (s % gait.step_len) / gait.step_len
    hip = np.array([s, HIP_Y + 0.03 * np.cos(2 * np.pi * u)])
    lean = np.radians(5 + 35 * np.exp(-s / 5))
    shoulder = hip + TRUNK * np.array([np.sin(lean), np.cos(lean)])
    p = np.zeros((N_KPTS, 2))
    for side, name in ((0, "left"), (1, "right")):
        fx, fy = gait.foot(s, side)
        ankle = np.array([fx, fy])
        p[K[f"{name}_hip"]] = hip
        p[K[f"{name}_ankle"]] = ankle
        p[K[f"{name}_knee"]] = _knee(hip, ankle)
        p[K[f"{name}_heel"]] = ankle + [-0.05, -ANKLE_H]
        p[K[f"{name}_big_toe"]] = ankle + [0.15, -ANKLE_H]
        p[K[f"{name}_small_toe"]] = ankle + [0.13, -ANKLE_H]
        p[K[f"{name}_shoulder"]] = shoulder
        swing = 0.6 * np.sin(np.pi * s / gait.step_len + side * np.pi)
        elbow = shoulder + 0.3 * np.array([np.sin(swing), -np.cos(swing)])
        p[K[f"{name}_elbow"]] = elbow
        p[K[f"{name}_wrist"]] = elbow + 0.27 * np.array([np.sin(swing + 1.2), -np.cos(swing + 1.2)])
        p[K[f"{name}_eye"]] = shoulder + [0.08, 0.22]
        p[K[f"{name}_ear"]] = shoulder + [0.0, 0.2]
    p[K["nose"]] = shoulder + [0.12, 0.2]
    p[K["neck"]] = shoulder
    p[K["head"]] = shoulder + [0.03, 0.3]
    p[K["hip"]] = hip
    return p


@dataclass
class Scene:
    gait: Gait = field(default_factory=Gait)
    fps: float = 120.0
    duration: float = 2.2
    width: int = 640
    height: int = 360
    ppm: float = 50.0
    x0_px: float = 60.0
    ground_px: float = 320.0
    panning: bool = False
    seed: int = 0

    @property
    def t(self) -> np.ndarray:
        return np.arange(int(round(self.duration * self.fps))) / self.fps

    def camera(self) -> np.ndarray:
        """Camera x offset in pixels per frame (0 for a static camera)."""
        if not self.panning:
            return np.zeros(len(self.t))
        target = self.gait.s(self.t) * self.ppm - 0.25 * self.width
        cam = np.zeros(len(self.t))
        for i in range(1, len(cam)):
            cam[i] = cam[i - 1] + 0.15 * (max(target[i], 0) - cam[i - 1])
        return cam

    def image_keypoints(self) -> np.ndarray:
        cam = self.camera()
        out = np.zeros((len(self.t), N_KPTS, 2))
        for i, tt in enumerate(self.t):
            w = skeleton(self.gait, tt)
            out[i, :, 0] = self.x0_px + w[:, 0] * self.ppm - cam[i]
            out[i, :, 1] = self.ground_px - w[:, 1] * self.ppm
        return out

    def render(self, path: Path) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        cam = self.camera()
        bg_w = self.width + int(cam.max()) + 10
        noise = rng.integers(0, 255, (self.height, bg_w)).astype(np.uint8)
        texture = cv2.GaussianBlur(noise, (0, 0), 2.0)
        texture = cv2.normalize(texture, None, 30, 180, cv2.NORM_MINMAX)
        bg = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        kp = self.image_keypoints()
        frames = []
        for i in range(len(self.t)):
            c = int(round(cam[i]))
            img = bg[:, c : c + self.width].copy()
            x1, y1 = kp[i].min(axis=0) - 4
            x2, y2 = kp[i].max(axis=0) + 4
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), -1)
            frames.append(img)
        write_video(path, frames, self.fps)
        return kp


class FakeBackend:
    """Detects the white box; returns the scene's keypoints for each successive estimate() call."""

    name = "fake"

    def __init__(self, keypoints: np.ndarray, noise_px: float = 0.5, seed: int = 1):
        self.kp = keypoints
        self.noise = noise_px
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def detect(self, img: np.ndarray) -> np.ndarray:
        mask = img.min(axis=2) > 235
        ys, xs = np.nonzero(mask)
        if len(xs) < 50:
            return np.zeros((0, 5))
        return np.array([[xs.min(), ys.min(), xs.max(), ys.max(), 0.95]], dtype=float)

    def estimate(self, img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = self.kp[self.calls] + self.rng.normal(0, self.noise, self.kp[self.calls].shape)
        self.calls += 1
        return k[None], np.full((1, N_KPTS), 0.9)
