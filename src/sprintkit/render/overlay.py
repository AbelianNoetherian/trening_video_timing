"""Annotated video: skeleton, joint angles, speedometer, velocity/acceleration chart, splits and contacts."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from sprintkit.io.probe import VideoInfo
from sprintkit.io.reader import iter_frames
from sprintkit.kinematics.analysis import Kinematics
from sprintkit.pose.skeleton import EDGE_IDX, K, side_of

LEFT = (255, 160, 40)  # BGR
RIGHT = (40, 140, 255)
CENTER = (230, 230, 230)
WHITE = (255, 255, 255)
GREEN = (90, 220, 90)
YELLOW = (60, 220, 240)
FONT = cv2.FONT_HERSHEY_SIMPLEX
ENCODERS = ("libx264", "h264", "mpeg4")


@dataclass
class RenderOptions:
    realtime: bool = True
    slowmo: bool = True
    slowmo_fps: float = 30.0
    max_width: int = 1920
    pad_s: float = 0.4  # render a little before the first and after the last tracked frame


def _color(side: str) -> tuple[int, int, int]:
    return LEFT if side == "left" else RIGHT if side == "right" else CENTER


def _open_writer(path: Path, fps: float, width: int, height: int):
    container = av.open(str(path), mode="w")
    rate = Fraction(fps).limit_denominator(1001)
    last_error = None
    for codec in ENCODERS:
        try:
            stream = container.add_stream(codec, rate=rate)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            if codec == "libx264":
                stream.options = {"crf": "21", "preset": "veryfast"}
            elif codec == "mpeg4":
                stream.bit_rate = 12_000_000
            return container, stream
        except Exception as exc:  # noqa: BLE001 - try the next encoder
            last_error = exc
    container.close()
    raise RuntimeError(f"No usable video encoder found: {last_error}")


class _Writer:
    def __init__(self, path: Path, fps: float, width: int, height: int):
        self.path = path
        self.container, self.stream = _open_writer(path, fps, width, height)

    def write(self, img: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def _text(img, txt, org, scale, color=WHITE, thick=1):
    cv2.putText(img, txt, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img, x1, y1, x2, y2, alpha=0.55):
    x1, y1 = max(0, x1), max(0, y1)
    roi = img[y1:y2, x1:x2]
    if roi.size:
        img[y1:y2, x1:x2] = (roi * (1 - alpha)).astype(np.uint8)


class Overlay:
    def __init__(self, kin: Kinematics, width: int, height: int, scale: float):
        self.kin = kin
        self.w, self.h = width, height
        self.s = scale  # source -> output pixel scale
        self.u = max(height / 1080, 0.5)  # UI scale
        valid = np.flatnonzero(kin.valid)
        self.first, self.last = int(valid[0]), int(valid[-1])
        self.t0 = kin.timing.get("start_time_s")
        if self.t0 is None:
            self.t0 = float(kin.t[self.first])
        v = kin.speed
        top = float(np.nanmax(v)) if np.isfinite(v).any() else 10.0
        self.vmax_gauge = max(10.0, float(np.ceil(top + 1)))
        self.top_speed = top
        self.contact_at = {}
        for st in kin.steps:
            for i in range(st.td_frame, st.to_frame + 1):
                self.contact_at.setdefault(i, []).append(st)
        self._build_chart()

    # ------------------------------------------------------------------ chart
    def _build_chart(self) -> None:
        kin, u = self.kin, self.u
        self.cx1, self.cx2 = int(20 * u), self.w - int(20 * u)
        chart_h = int(min(200 * u, 0.22 * self.h))
        bottom = (self.h - int(15 * u) - chart_h, self.h - int(15 * u))
        top_y = int(min(240 * u, 0.4 * self.h))
        top = (top_y, top_y + chart_h)
        self.cy1, self.cy2 = min((bottom, top), key=self._athlete_overlap)
        t = kin.t
        lo_t = t[max(0, self.first)]
        hi_t = t[min(len(t) - 1, self.last)]
        self.t_range = (lo_t, max(hi_t, lo_t + 1e-3))
        self.v_range = (0.0, self.vmax_gauge)
        acc = kin.accel[np.isfinite(kin.accel)]
        amax = max(4.0, float(np.nanmax(np.abs(acc)))) if len(acc) else 4.0
        self.a_range = (-amax, amax)
        layer = np.zeros((self.h, self.w, 3), np.uint8)
        mask = np.zeros((self.h, self.w), np.uint8)
        cv2.rectangle(mask, (self.cx1, self.cy1), (self.cx2, self.cy2), 255, -1)
        # grid
        for vv in range(0, int(self.vmax_gauge) + 1, 2):
            y = self._vy(vv)
            cv2.line(layer, (self.cx1, y), (self.cx2, y), (70, 70, 70), 1)
            _text(layer, f"{vv}", (self.cx1 + 4, y - 3), 0.4 * u, (180, 180, 180))
        y0 = self._ay(0)
        cv2.line(layer, (self.cx1, y0), (self.cx2, y0), (90, 60, 60), 1)
        for sp in kin.splits:
            tt = sp["time_s"] + self.t0
            x = self._tx(tt)
            cv2.line(layer, (x, self.cy1), (x, self.cy2), (110, 110, 110), 1)
            _text(layer, f"{sp['distance_m']:g}m", (x + 3, self.cy1 + int(14 * u)), 0.42 * u, (200, 200, 200))
        for st in kin.steps:
            x1, x2 = self._tx(t[st.td_frame]), self._tx(t[st.to_frame])
            y = self.cy2 - int(6 * u)
            cv2.rectangle(layer, (x1, y), (max(x2, x1 + 1), self.cy2 - 1), _color(st.side), -1)
        # CI band + curves
        ok = np.isfinite(kin.speed)
        idx = np.flatnonzero(ok)
        if len(idx) > 1:
            upper = [(self._tx(t[i]), self._vy(kin.speed[i] + kin.speed_ci[i])) for i in idx]
            lower = [(self._tx(t[i]), self._vy(kin.speed[i] - kin.speed_ci[i])) for i in idx[::-1]]
            band = np.zeros_like(layer)
            cv2.fillPoly(band, [np.array(upper + lower, np.int32)], (90, 70, 30))
            layer = cv2.add(layer, band)
            self._poly(layer, kin.accel, self._ay, (80, 80, 230), 1)
            self._poly(layer, kin.speed_detail, self._vy, (150, 150, 150), 1)
            self._poly(layer, kin.speed, self._vy, YELLOW, 2)
        _text(layer, "speed (m/s)", (self.cx1 + int(30 * u), self.cy1 + int(16 * u)), 0.45 * u, YELLOW)
        _text(layer, "accel", (self.cx1 + int(150 * u), self.cy1 + int(16 * u)), 0.45 * u, (80, 80, 230))
        self.chart_layer, self.chart_mask = layer, mask

    def _athlete_overlap(self, band: tuple[int, int]) -> float:
        """Fraction of frames in which the athlete's box overlaps a horizontal band of the frame."""
        k = self.kin.keypoints[self.first : self.last + 1] * self.s
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            y1, y2 = np.nanmin(k[..., 1], axis=1), np.nanmax(k[..., 1], axis=1)
        ok = np.isfinite(y1) & np.isfinite(y2)
        return float(np.mean((y2[ok] > band[0]) & (y1[ok] < band[1]))) if ok.any() else 0.0

    def _poly(self, img, y, fy, color, thick):
        t = self.kin.t
        for a, b in _segments(np.isfinite(y)):
            pts = np.array([(self._tx(t[i]), fy(y[i])) for i in range(a, b)], np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, color, max(1, int(thick * self.u)), cv2.LINE_AA)

    def _tx(self, tt: float) -> int:
        lo, hi = self.t_range
        return int(self.cx1 + (tt - lo) / (hi - lo) * (self.cx2 - self.cx1))

    def _vy(self, v: float) -> int:
        lo, hi = self.v_range
        v = min(max(v, lo), hi)
        return int(self.cy2 - (v - lo) / (hi - lo) * (self.cy2 - self.cy1))

    def _ay(self, a: float) -> int:
        lo, hi = self.a_range
        a = min(max(a, lo), hi)
        return int(self.cy2 - (a - lo) / (hi - lo) * (self.cy2 - self.cy1))

    # ------------------------------------------------------------------ per frame
    def draw(self, img: np.ndarray, i: int) -> np.ndarray:
        kin, u = self.kin, self.u
        self._skeleton(img, i)
        # chart
        _panel(img, self.cx1, self.cy1, self.cx2, self.cy2, 0.6)
        np.copyto(img, np.maximum(img, self.chart_layer), where=self.chart_layer.any(axis=2, keepdims=True))
        x = self._tx(kin.t[i])
        if self.cx1 <= x <= self.cx2:
            cv2.line(img, (x, self.cy1), (x, self.cy2), WHITE, 1)
            if np.isfinite(kin.speed[i]):
                cv2.circle(img, (x, self._vy(kin.speed[i])), int(5 * u), YELLOW, -1)
        self._gauge(img, i)
        self._info(img, i)
        return img

    def _pt(self, p) -> tuple[int, int]:
        return int(p[0] * self.s), int(p[1] * self.s)

    def _skeleton(self, img, i):
        k, sc = self.kin.keypoints[i], self.kin.scores[i]
        if not np.isfinite(k).any():
            return
        th = max(2, int(3 * self.u))
        for a, b in EDGE_IDX:
            if sc[a] < 0.3 or sc[b] < 0.3 or not (np.all(np.isfinite(k[a])) and np.all(np.isfinite(k[b]))):
                continue
            side = side_of(a) if side_of(a) != "center" else side_of(b)
            cv2.line(img, self._pt(k[a]), self._pt(k[b]), _color(side), th, cv2.LINE_AA)
        for j in range(len(k)):
            if sc[j] >= 0.3 and np.all(np.isfinite(k[j])):
                cv2.circle(img, self._pt(k[j]), th + 1, _color(side_of(j)), -1, cv2.LINE_AA)
        ang = self.kin.angles
        fs = 0.5 * self.u
        for side in ("left", "right"):
            for joint, key in (("knee", f"knee_flexion_{side}"), ("hip", f"hip_flexion_{side}")):
                p = k[K[f"{side}_{joint}"]]
                v = ang[key][i]
                if np.all(np.isfinite(p)) and np.isfinite(v):
                    q = self._pt(p)
                    _text(img, f"{v:.0f}", (q[0] + int(8 * self.u), q[1]), fs, _color(side))
        neck = (k[K["left_shoulder"]] + k[K["right_shoulder"]]) / 2
        hip = (k[K["left_hip"]] + k[K["right_hip"]]) / 2
        lean = ang["trunk_lean"][i]
        if np.all(np.isfinite(neck)) and np.all(np.isfinite(hip)) and np.isfinite(lean):
            h0, n0 = self._pt(hip), self._pt(neck)
            length = int(np.hypot(n0[0] - h0[0], n0[1] - h0[1]))
            cv2.line(img, h0, (h0[0], h0[1] - length), (200, 200, 200), 1, cv2.LINE_AA)
            _text(img, f"trunk {lean:.0f}", (n0[0] + int(10 * self.u), n0[1] - int(10 * self.u)), fs, WHITE)
        for st in self.contact_at.get(i, []):
            foot = (
                k[K[f"{st.side}_heel"]]
                if np.all(np.isfinite(k[K[f"{st.side}_heel"]]))
                else k[K[f"{st.side}_ankle"]]
            )
            if np.all(np.isfinite(foot)):
                q = self._pt(foot)
                cv2.ellipse(img, (q[0], q[1] + int(6 * self.u)), (int(26 * self.u), int(8 * self.u)), 0, 0, 360,
                            _color(st.side), 2, cv2.LINE_AA)  # fmt: skip
                if st.gct_s:
                    _text(img, f"{st.gct_s * 1000:.0f} ms", (q[0] - int(25 * self.u), q[1] + int(30 * self.u)),
                          fs, _color(st.side))  # fmt: skip

    def _gauge(self, img, i):
        u = self.u
        r = int(95 * u)
        cx, cy = self.w - r - int(30 * u), r + int(40 * u)
        _panel(img, cx - r - int(15 * u), cy - r - int(15 * u), cx + r + int(15 * u), cy + int(70 * u), 0.6)
        start_deg, end_deg = 150, 390
        cv2.ellipse(
            img, (cx, cy), (r, r), 0, start_deg, end_deg, (110, 110, 110), max(2, int(6 * u)), cv2.LINE_AA
        )
        v = self.kin.speed[i]

        def ang(val):
            return np.radians(
                start_deg + (end_deg - start_deg) * min(max(val, 0), self.vmax_gauge) / self.vmax_gauge
            )

        for tick in range(0, int(self.vmax_gauge) + 1, 2):
            a = ang(tick)
            p1 = (int(cx + (r - 12 * u) * np.cos(a)), int(cy + (r - 12 * u) * np.sin(a)))
            p2 = (int(cx + r * np.cos(a)), int(cy + r * np.sin(a)))
            cv2.line(img, p1, p2, (200, 200, 200), 1, cv2.LINE_AA)
            p3 = (
                int(cx + (r - 30 * u) * np.cos(a)) - int(7 * u),
                int(cy + (r - 30 * u) * np.sin(a)) + int(5 * u),
            )
            _text(img, str(tick), p3, 0.4 * u, (200, 200, 200))
        if np.isfinite(self.top_speed):
            a = ang(self.top_speed)
            cv2.circle(img, (int(cx + r * np.cos(a)), int(cy + r * np.sin(a))), int(5 * u), GREEN, -1)
        if np.isfinite(v):
            end = int(start_deg + (end_deg - start_deg) * min(max(v, 0), self.vmax_gauge) / self.vmax_gauge)
            cv2.ellipse(img, (cx, cy), (r, r), 0, start_deg, end, YELLOW, max(2, int(6 * u)), cv2.LINE_AA)
            a = ang(v)
            cv2.line(img, (cx, cy), (int(cx + (r - 8 * u) * np.cos(a)), int(cy + (r - 8 * u) * np.sin(a))),
                     WHITE, max(2, int(3 * u)), cv2.LINE_AA)  # fmt: skip
            _text(img, f"{v:4.1f}", (cx - int(48 * u), cy + int(45 * u)), 1.3 * u, WHITE, max(2, int(3 * u)))
            _text(img, "m/s", (cx + int(45 * u), cy + int(45 * u)), 0.5 * u, WHITE)
            _text(img, f"{v * 3.6:.1f} km/h", (cx - int(40 * u), cy + int(68 * u)), 0.55 * u, (210, 210, 210))
        cv2.circle(img, (cx, cy), int(6 * u), WHITE, -1)

    def _info(self, img, i):
        kin, u = self.kin, self.u
        _panel(img, 0, 0, int(360 * u), int(150 * u), 0.55)
        tt = kin.t[i] - self.t0
        d = kin.distance[i]
        a = kin.accel[i]
        lines = [
            (f"t {tt:6.3f} s", 0.85),
            (f"d {d:5.1f} m" if np.isfinite(d) else "d   -", 0.85),
            (f"a {a:+4.1f} m/s2" if np.isfinite(a) else "", 0.6),
            (f"{kin.fps:.0f} fps  {kin.camera_mode}  frame {i}", 0.45),
        ]
        y = int(36 * u)
        for txt, s in lines:
            if txt:
                _text(img, txt, (int(14 * u), y), s * u, WHITE, max(1, int(2 * u)) if s > 0.7 else 1)
            y += int(34 * u) if s > 0.7 else int(26 * u)
        total = kin.timing.get("total_time_s")
        fin = kin.timing.get("finish_time_s")
        if total is not None and fin is not None and kin.t[i] >= fin:
            _text(img, f"{kin.timing.get('distance_m', 0):g} m: {total:.2f} s", (int(14 * u), int(190 * u)),
                  1.0 * u, GREEN, max(2, int(2 * u)))  # fmt: skip


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    from sprintkit.kinematics.signal import runs

    return runs(mask)


def render_video(
    info: VideoInfo,
    kin: Kinematics,
    out_dir: Path,
    options: RenderOptions | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> dict[str, str]:
    opts = options or RenderOptions()
    progress = progress or (lambda m, f: None)
    scale = min(1.0, opts.max_width / info.width)
    w = int(info.width * scale) // 2 * 2
    h = int(info.height * scale) // 2 * 2
    overlay = Overlay(kin, w, h, scale)
    pad = int(opts.pad_s * info.fps)
    start = max(0, overlay.first - pad)
    stop = min(info.n_frames, overlay.last + pad + 1)

    writers: dict[str, tuple[_Writer, int]] = {}
    out_fps = min(info.fps, 60.0)
    if opts.realtime:
        stride = max(1, round(info.fps / out_fps))
        writers["annotated_realtime"] = (
            _Writer(out_dir / "annotated_realtime.mp4", info.fps / stride, w, h),
            stride,
        )
    slow_factor = info.fps / opts.slowmo_fps
    if opts.slowmo and slow_factor >= 1.5:
        writers["annotated_slowmo"] = (_Writer(out_dir / "annotated_slowmo.mp4", opts.slowmo_fps, w, h), 1)
    if not writers:
        return {}
    try:
        for idx, img in iter_frames(info.path, start, stop):
            if scale != 1.0:
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            img = overlay.draw(img, idx)
            for writer, stride in writers.values():
                if (idx - start) % stride == 0:
                    writer.write(img)
            progress("Rendering video", (idx - start + 1) / (stop - start))
    finally:
        for writer, _ in writers.values():
            writer.close()
    out = {name: str(w_.path) for name, (w_, _) in writers.items()}
    if "annotated_slowmo" in out:
        out["slowmo_factor"] = f"{slow_factor:.1f}x"
    return out


def render_frame(info: VideoInfo, kin: Kinematics, index: int, max_width: int = 1280) -> np.ndarray:
    """Single annotated frame (for previews)."""
    from sprintkit.io.reader import read_frame

    scale = min(1.0, max_width / info.width)
    w, h = int(info.width * scale) // 2 * 2, int(info.height * scale) // 2 * 2
    img = cv2.resize(read_frame(info.path, index), (w, h), interpolation=cv2.INTER_AREA)
    return Overlay(kin, w, h, scale).draw(img, index)
