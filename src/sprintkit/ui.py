"""Streamlit UI. Start with `sprintkit app`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from sprintkit.config import resolve_data_paths
from sprintkit.context import AnalysisContext, AthleteHint, Gate, ModelConfig, TwoPointCalibration
from sprintkit.io.ingest import ingest_inbox, list_clips, output_dir_for
from sprintkit.io.probe import probe_video
from sprintkit.io.reader import read_frame
from sprintkit.technique.rules import PHASE_LABEL

st.set_page_config(page_title="sprintkit", layout="wide")
paths = resolve_data_paths().ensure()


@st.cache_data(show_spinner=False)
def _probe(path: str, fps: float | None, mtime: float):
    return probe_video(path, fps)


@st.cache_data(show_spinner=False)
def _frame(path: str, index: int, width: int = 1280) -> np.ndarray:
    img = read_frame(path, index)
    scale = width / img.shape[1]
    small = cv2.resize(img, (width, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def _profile() -> dict:
    return json.loads(paths.profile.read_text(encoding="utf-8")) if paths.profile.exists() else {}


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("sprintkit")
    st.caption(f"Data folder: `{paths.root}`")
    with st.expander("Add clips", expanded=not list_clips(paths)):
        st.write(f"Copy originals from the phone (`DCIM/Camera`) to `{paths.inbox}`, or upload here.")
        uploads = st.file_uploader("Upload videos", type=["mp4", "mov", "m4v"], accept_multiple_files=True)
        if uploads and st.button("Save uploads to inbox"):
            for up in uploads:
                with (paths.inbox / up.name).open("wb") as fh:
                    shutil.copyfileobj(up, fh)
            st.success(f"Saved {len(uploads)} file(s)")
        if st.button("Ingest inbox -> library"):
            for r in ingest_inbox(paths):
                (st.error if r.status == "error" else st.info)(f"{r.status}: {r.source.name} {r.message}")
    prof = _profile()
    with st.expander("Athlete profile"):
        h = st.number_input("Height (m)", 1.2, 2.3, float(prof.get("height_m") or 1.75), 0.01)
        m = st.number_input("Mass (kg)", 30.0, 160.0, float(prof.get("mass_kg") or 75.0), 0.5)
        if st.button("Save profile"):
            paths.profile.write_text(json.dumps({"height_m": h, "mass_kg": m}), encoding="utf-8")
            st.success("Saved")
    with st.expander("Pose model"):
        quality = st.selectbox("Quality", ["balanced", "performance", "lightweight"])
        device = st.selectbox("Device", ["cpu", "cuda", "mps"])
        det_model = st.text_input("Custom detector (YOLOX ONNX path/URL)", "")
        pose_model = st.text_input("Custom pose model (RTMPose Halpe26 ONNX path/URL)", "")
        pose_input = st.text_input("Pose input size 'w,h' (custom model only)", "")

clips = list_clips(paths)
if not clips:
    st.info("No clips yet. Add videos in the sidebar.")
    st.stop()
labels = {c.relative_to(paths.root).as_posix(): c for c in clips}
choice = st.selectbox("Clip", list(labels))
clip = labels[choice]
out_dir = output_dir_for(clip, paths)
saved_ctx = AnalysisContext.load(out_dir / "context.json") if (out_dir / "context.json").exists() else None

tab_setup, tab_results = st.tabs(["Setup & run", "Results"])

# ------------------------------------------------------------------ setup
with tab_setup:
    base = saved_ctx or AnalysisContext()
    c1, c2, c3 = st.columns(3)
    fps_override = c1.number_input(
        "Capture fps override (0 = from file)", 0.0, 1000.0, float(base.fps or 0), 1.0
    )
    info = _probe(str(clip), fps_override or None, clip.stat().st_mtime)
    c1.write(f"**{info.fps:.1f} fps** ({info.timebase_source}), {info.width}x{info.height}, "
             f"{info.n_frames} frames, {info.duration_s:.2f} s")  # fmt: skip
    for w in info.warnings:
        c1.warning(w)
    distance = c2.number_input(
        "Rep distance from start (m, 0 = unknown)", 0.0, 400.0, float(base.distance_m or 0)
    )
    mode = c2.selectbox(
        "Camera", ["auto", "static", "panning"], ["auto", "static", "panning"].index(base.camera_mode)
    )
    resisted = c2.checkbox("Resisted / sled", base.resisted)
    height = c3.number_input(
        "Athlete height (m, 0 = profile)", 0.0, 2.3, float(base.athlete.height_m or 0), 0.01
    )
    trim_on = c3.checkbox("Analyse a frame range only", base.trim is not None)
    trim = None
    if trim_on:
        lo, hi = base.trim or (0, info.n_frames)
        trim = c3.slider("Frames", 0, info.n_frames, (int(lo), int(hi)))
    start_frame = c3.number_input("Manual first-movement frame (-1 = auto)", -1, info.n_frames - 1,
                                  int(base.start_frame) if base.start_frame is not None else -1)  # fmt: skip
    start_offset = c3.number_input("Hip behind start line in set position (m, -1 = estimate)", -1.0, 3.0,
                                   float(base.start_offset_m) if base.start_offset_m is not None else -1.0, 0.05)  # fmt: skip

    st.subheader("Photocells (optional)")
    g1, g2 = st.columns([2, 1])
    gate_df = g1.data_editor(
        pd.DataFrame([g.model_dump() for g in base.gates] or [{"distance_m": None, "time_s": None}]),
        num_rows="dynamic", column_config={"distance_m": "Gate distance (m)", "time_s": "Time (s)"},
        key=f"gates_{clip}",
    )  # fmt: skip
    gate_zero = g2.radio(
        "Gate time 0 is", ["movement", "free"], ["movement", "free"].index(base.gate_zero),
        format_func=lambda v: "the athlete's first movement" if v == "movement" else "unknown (fit offset, >= 3 gates)",
    )  # fmt: skip
    trust = g2.checkbox("Pin the curve to the gate splits", base.trust_gates)

    st.subheader("Calibration and athlete selection (optional)")
    frame_idx = st.slider(
        "Frame", 0, info.n_frames - 1, int(base.calibration.frame) if base.calibration else 0
    )
    img = _frame(str(clip), frame_idx)
    scale = info.width / img.shape[1]
    # Points and athlete hint live in session state, seeded once per clip from the saved context so that
    # clearing them really clears them.
    pts_key, hint_key, click_key = f"pts_{clip}", f"hint_{clip}", f"lastclick_{clip}"
    if pts_key not in st.session_state:
        st.session_state[pts_key] = [base.calibration.p1, base.calibration.p2] if base.calibration else []
        st.session_state[hint_key] = base.athlete_hint
    click_mode = st.radio("Click to", ["mark calibration points (2)", "mark the athlete"], horizontal=True)
    shown = img.copy()
    for p in st.session_state[pts_key]:
        cv2.drawMarker(shown, (int(p[0] / scale), int(p[1] / scale)), (255, 40, 40), cv2.MARKER_CROSS, 24, 2)
    hint = st.session_state[hint_key]
    if hint and hint.frame == frame_idx:
        cv2.circle(shown, (int(hint.x / scale), int(hint.y / scale)), 12, (40, 255, 40), 2)
    try:
        from streamlit_image_coordinates import streamlit_image_coordinates

        click = streamlit_image_coordinates(shown, key=f"img_{clip}_{frame_idx}")
    except ImportError:
        st.image(shown)
        click = None
    # The component keeps returning its last click on every rerun; only act on new clicks.
    click_id = (frame_idx, click.get("x"), click.get("y"), click.get("unix_time")) if click else None
    if click and click_id != st.session_state.get(click_key):
        st.session_state[click_key] = click_id
        xy = (click["x"] * scale, click["y"] * scale)
        if click_mode.startswith("mark calibration"):
            st.session_state[pts_key] = (st.session_state[pts_key] + [xy])[-2:]
        else:
            st.session_state[hint_key] = AthleteHint(frame=frame_idx, x=xy[0], y=xy[1])
        st.rerun()
    k1, k2, k3 = st.columns(3)
    if k3.button("Clear points / athlete"):
        st.session_state[pts_key] = []
        st.session_state[hint_key] = None
        st.rerun()
    pts = st.session_state[pts_key]
    hint = st.session_state[hint_key]
    k1.write("Points: " + ", ".join(f"({p[0]:.0f}, {p[1]:.0f})" for p in pts) if pts else "No points")
    calib_dist = k2.number_input("Distance between points (m)", 0.0, 200.0,
                                 float(base.calibration.distance_m) if base.calibration else 0.0)  # fmt: skip
    lines = k2.checkbox("Points are the start and finish lines (static camera)",
                        base.calibration.start_finish if base.calibration else False)  # fmt: skip
    if hint:
        k3.write(f"Athlete marked at frame {hint.frame}")

    render_video = st.checkbox("Render annotated videos", True)
    if st.button("Analyse", type="primary"):
        gates = [Gate(distance_m=float(r.distance_m), time_s=float(r.time_s)) for r in gate_df.itertuples()
                 if pd.notna(r.distance_m) and pd.notna(r.time_s)]  # fmt: skip
        model = ModelConfig(
            quality=quality, device=device, det_model=det_model or None, pose_model=pose_model or None,
            pose_input_size=tuple(int(v) for v in pose_input.split(",")) if pose_input else None,
        )  # fmt: skip
        ctx = AnalysisContext(
            fps=fps_override or None, camera_mode=mode, distance_m=distance or None,
            athlete={"height_m": height or prof.get("height_m"), "mass_kg": prof.get("mass_kg")},
            calibration=TwoPointCalibration(p1=pts[0], p2=pts[1], distance_m=calib_dist, frame=frame_idx,
                                            start_finish=lines) if len(pts) == 2 and calib_dist > 0 else None,
            gates=gates, gate_zero=gate_zero, trust_gates=trust,
            start_frame=None if start_frame < 0 else int(start_frame),
            start_offset_m=None if start_offset < 0 else start_offset, athlete_hint=hint, resisted=resisted,
            trim=tuple(trim) if trim else None, models=model,
        )  # fmt: skip
        from sprintkit.pipeline import run_analysis
        from sprintkit.render.overlay import RenderOptions

        bar = st.progress(0.0, "Starting")
        try:
            run_analysis(
                clip, ctx, out_dir,
                render=RenderOptions() if render_video else RenderOptions(realtime=False, slowmo=False),
                progress=lambda msg, f: bar.progress(min(max(f, 0.0), 1.0), msg),
            )  # fmt: skip
            st.success("Done - see the Results tab.")
        except Exception as exc:  # noqa: BLE001 - show the error in the UI
            st.exception(exc)

# ------------------------------------------------------------------ results
with tab_results:
    if not (out_dir / "metrics.json").exists():
        st.info("Not analysed yet.")
        st.stop()
    from sprintkit.pipeline import load_analysis
    from sprintkit.render.overlay import render_frame
    from sprintkit.render.report import angle_figure, speed_figure

    loaded = load_analysis(clip, out_dir)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    s, tm = metrics["summary"], metrics["timing"]
    cols = st.columns(5)
    cols[0].metric(
        "Top speed", f"{s['top_speed_ms']:.2f} m/s", f"± {s['top_speed_ci95_ms']:.2f}", delta_color="off"
    )
    if tm.get("total_time_s"):
        cols[1].metric(f"Time {tm['distance_m']:g} m", f"{tm['total_time_s']:.2f} s",
                       f"± {tm['total_time_ci95_s']:.3f}", delta_color="off")  # fmt: skip
    cols[2].metric("Distance tracked", f"{s['distance_tracked_m']} m")
    cols[3].metric("Steps", s["n_steps"])
    cols[4].metric("Camera", metrics["camera"]["mode"])
    for w in metrics["warnings"]:
        st.warning(w)

    v1, v2 = st.columns(2)
    for col, key, label in ((v1, "annotated_slowmo", "Slow motion"), (v2, "annotated_realtime", "Real time")):
        path = metrics["outputs"].get(key)
        if path and Path(path).exists():
            col.caption(label)
            col.video(path)
    report = out_dir / "report.html"
    st.download_button("Download HTML report", report.read_bytes(), report.name, "text/html")
    st.caption(f"Outputs: `{out_dir}`")

    st.subheader("What to work on")
    for f in metrics["findings"]:
        if f["severity"] == "good":
            continue
        with st.expander(f"[{f['severity']}] {f['title']} - {PHASE_LABEL.get(f['phase'], f['phase'])}"):
            st.write(f["explanation"])
            if f["value"] is not None:
                st.write(f"Measured **{f['value']:g}**, typical {f['expected']} ({f['n_steps']} steps, "
                         f"confidence {f['confidence']})")  # fmt: skip
            if f["cues"]:
                st.write("**Cues:** " + "; ".join(f["cues"]))
            if f["drills"]:
                st.write("**Drills:** " + "; ".join(f["drills"]))
    good = [f["title"] for f in metrics["findings"] if f["severity"] == "good"]
    if good:
        st.success("Looks good: " + ", ".join(good))

    if loaded:
        info_r, kin, _, _ = loaded
        valid = np.flatnonzero(kin.valid)
        st.subheader("Frame-by-frame")
        idx = st.slider("Frame ", int(valid[0]), int(valid[-1]), int(valid[len(valid) // 2]))
        f1, f2 = st.columns([3, 2])
        f1.image(cv2.cvtColor(render_frame(info_r, kin, idx), cv2.COLOR_BGR2RGB))
        fig = speed_figure(kin)
        t0 = kin.timing.get("start_time_s") or float(kin.t[valid[0]])
        fig.add_vline(x=float(kin.t[idx] - t0), line={"color": "black"})
        f2.plotly_chart(fig, use_container_width=True)
        st.plotly_chart(angle_figure(kin), use_container_width=True)
    st.subheader("Steps")
    st.dataframe(pd.DataFrame(metrics["steps"]), use_container_width=True)
    if metrics["splits"]:
        st.subheader("Splits")
        st.dataframe(pd.DataFrame(metrics["splits"]), use_container_width=True)
    if metrics.get("gates"):
        st.subheader("Photocells")
        st.dataframe(pd.DataFrame(metrics["gates"]["gates"]), use_container_width=True)
