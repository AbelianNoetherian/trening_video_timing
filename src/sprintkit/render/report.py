"""Self-contained interactive HTML report (Plotly)."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sprintkit.kinematics.analysis import Kinematics
from sprintkit.technique.rules import PHASE_LABEL, Finding

SEV_COLOR = {"major": "#d9534f", "moderate": "#f0ad4e", "minor": "#5bc0de", "info": "#999", "good": "#5cb85c"}
CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f4f5f7;color:#222}
main{max-width:1200px;margin:auto;padding:24px}
h1{margin:0 0 4px} .sub{color:#666;margin-bottom:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:20px}
.card{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 3px #0001}
.card .v{font-size:26px;font-weight:600} .card .l{color:#666;font-size:13px}
section{background:#fff;border-radius:10px;padding:16px 20px;margin-bottom:18px;box-shadow:0 1px 3px #0001}
table{border-collapse:collapse;width:100%;font-size:13px} th,td{padding:5px 8px;border-bottom:1px solid #eee;text-align:right}
th:first-child,td:first-child{text-align:left} .warn{background:#fff6e5;border-left:4px solid #f0ad4e;padding:8px 12px;margin:6px 0}
.f{border-left:5px solid #ccc;padding:8px 14px;margin:10px 0;background:#fafafa}
.f h4{margin:0 0 4px} .tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;color:#fff;margin-left:6px}
.muted{color:#777;font-size:12px}
"""


def _fmt(v, nd=2, unit=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}{unit}" if isinstance(v, float | int) else html.escape(str(v))


def _table(rows: list[dict], cols: list[tuple[str, str, int]]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label, _ in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{_fmt(r.get(k), nd)}</td>" for k, _, nd in cols) + "</tr>" for r in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def speed_figure(kin: Kinematics) -> go.Figure:
    t0 = kin.timing.get("start_time_s") or float(kin.t[np.flatnonzero(kin.valid)[0]])
    t = kin.t - t0
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Speed (m/s)", "Acceleration (m/s²)", "Distance (m)"))  # fmt: skip
    ok = np.isfinite(kin.speed)
    fig.add_trace(go.Scatter(x=t[ok], y=(kin.speed + kin.speed_ci)[ok], line={"width": 0}, showlegend=False,
                             hoverinfo="skip"), 1, 1)  # fmt: skip
    fig.add_trace(go.Scatter(x=t[ok], y=(kin.speed - kin.speed_ci)[ok], fill="tonexty", line={"width": 0},
                             fillcolor="rgba(240,173,78,0.25)", name="95% band", hoverinfo="skip"), 1, 1)  # fmt: skip
    fig.add_trace(
        go.Scatter(x=t, y=kin.speed_detail, name="within-step speed", line={"color": "#bbb", "width": 1}),
        1,
        1,
    )
    fig.add_trace(go.Scatter(x=t, y=kin.speed, name="speed", line={"color": "#e67e22", "width": 3}), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=kin.accel, name="acceleration", line={"color": "#2c7fb8"}), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=kin.distance, name="distance", line={"color": "#333"}), 3, 1)
    for s in kin.splits:
        fig.add_vline(x=s["time_s"], line={"color": "#ccc", "dash": "dot"})
    for st in kin.steps:
        fig.add_vrect(x0=kin.t[st.td_frame] - t0, x1=kin.t[st.to_frame] - t0, row=1, col=1, line_width=0,
                      fillcolor="#3498db" if st.side == "left" else "#e74c3c", opacity=0.12)  # fmt: skip
    fig.update_layout(height=720, margin={"l": 50, "r": 20, "t": 40, "b": 40}, hovermode="x unified")
    fig.update_xaxes(title_text="time from start (s)", row=3, col=1)
    return fig


def angle_figure(kin: Kinematics) -> go.Figure:
    t0 = kin.timing.get("start_time_s") or float(kin.t[np.flatnonzero(kin.valid)[0]])
    t = kin.t - t0
    groups = [("Trunk lean", ["trunk_lean"]), ("Thigh (from vertical)", ["thigh_left", "thigh_right"]),
              ("Knee flexion", ["knee_flexion_left", "knee_flexion_right"]),
              ("Shin (from vertical)", ["shin_left", "shin_right"])]  # fmt: skip
    fig = make_subplots(rows=len(groups), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[g for g, _ in groups])  # fmt: skip
    colors = {"left": "#3498db", "right": "#e74c3c"}
    for r, (_, keys) in enumerate(groups, 1):
        for key in keys:
            side = "left" if key.endswith("left") else "right" if key.endswith("right") else None
            y = np.where(kin.valid, kin.angles[key], np.nan)
            fig.add_trace(go.Scatter(x=t, y=y, name=key, line={"color": colors.get(side, "#333"), "width": 1.5},
                                     showlegend=r == 2 or r == 1), r, 1)  # fmt: skip
        for st in kin.steps:
            fig.add_vrect(x0=kin.t[st.td_frame] - t0, x1=kin.t[st.to_frame] - t0, row=r, col=1, line_width=0,
                          fillcolor=colors.get(st.side, "#999"), opacity=0.1)  # fmt: skip
    fig.update_layout(height=820, margin={"l": 50, "r": 20, "t": 40, "b": 40}, hovermode="x unified")
    fig.update_yaxes(title_text="deg")
    return fig


def _finding_html(f: Finding) -> str:
    color = SEV_COLOR[f.severity]
    phase = PHASE_LABEL.get(f.phase, f.phase)
    cues = "".join(f"<li>{html.escape(c)}</li>" for c in f.cues)
    drills = "".join(f"<li>{html.escape(d)}</li>" for d in f.drills)
    extra = ""
    if cues:
        extra += f"<div><b>Cues</b><ul>{cues}</ul></div>"
    if drills:
        extra += f"<div><b>Drills</b><ul>{drills}</ul></div>"
    value = (
        ""
        if f.value is None
        else f" &middot; measured <b>{f.value:g}</b> (typical {html.escape(f.expected)})"
    )
    return (
        f'<div class="f" style="border-color:{color}"><h4>{html.escape(f.title)}'
        f'<span class="tag" style="background:{color}">{f.severity}</span>'
        f'<span class="tag" style="background:#777">confidence: {f.confidence}</span></h4>'
        f'<div class="muted">{phase}{value} &middot; {f.n_steps} steps</div>'
        f"<p>{html.escape(f.explanation)}</p>{extra}</div>"
    )


def write_report(path: Path, title: str, result: dict, kin: Kinematics, findings: list[Finding]) -> None:
    s = kin.summary
    tm = kin.timing
    cards = [
        ("Top speed", f"{s['top_speed_ms']:.2f} m/s", f"± {s['top_speed_ci95_ms']:.2f} &middot; {s['top_speed_kmh']} km/h"),
        ("Time", f"{tm['total_time_s']:.2f} s" if tm.get("total_time_s") else "-",
         f"{_fmt(tm.get('distance_m'), 0)} m ± {_fmt(tm.get('total_time_ci95_s'), 3)} s" if tm.get("total_time_s") else tm.get("origin", "")),
        ("Distance tracked", f"{s['distance_tracked_m']} m", f"origin: {kin.origin}"),
        ("Steps", str(s["n_steps"]), f"mean contact {_fmt(s.get('mean_gct_s'), 3)} s" if s.get("mean_gct_s") else ""),
        ("Video", f"{kin.fps:.0f} fps", f"{kin.camera_mode} camera &middot; athlete {s['athlete_height_px']} px"),
    ]  # fmt: skip
    card_html = "".join(
        f'<div class="card"><div class="l">{label}</div><div class="v">{v}</div><div class="muted">{sub}</div></div>'
        for label, v, sub in cards
    )
    warnings = "".join(f'<div class="warn">{html.escape(w)}</div>' for w in result.get("warnings", []))
    issues = [f for f in findings if f.severity != "good"]
    good = [f for f in findings if f.severity == "good"]
    findings_html = "".join(_finding_html(f) for f in issues) or "<p>No issues flagged.</p>"
    good_html = "".join(
        f"<li>{html.escape(f.title)} - {f.value:g} ({html.escape(f.expected)}) "
        f'<span class="muted">confidence {f.confidence}</span></li>'
        for f in good
    )
    profile = kin.profile
    prof_html = ""
    if profile and "vmax_fit_ms" in profile:
        prof_html = _table([profile], [("vmax_fit_ms", "v max (m/s)", 2), ("tau_s", "tau (s)", 3),
                                       ("max_accel_ms2", "max accel (m/s²)", 2), ("F0_N_per_kg", "F0 (N/kg)", 2),
                                       ("V0_ms", "V0 (m/s)", 2), ("Pmax_W_per_kg", "Pmax (W/kg)", 2)])  # fmt: skip
        if profile.get("note"):
            prof_html += f'<p class="muted">{html.escape(profile["note"])}</p>'
        if profile.get("mass_assumed"):
            prof_html += (
                '<p class="muted">Body mass assumed 75 kg (only affects the air-resistance term).</p>'
            )
    elif profile.get("note"):
        prof_html = f'<p class="muted">{html.escape(profile["note"])}</p>'
    gates_html = ""
    if kin.gates is not None and kin.gates.rows:
        gates_html = (
            f"<section><h2>Photocells</h2><p class='muted'>Mode: {kin.gates.mode}, scale correction "
            f"x{kin.gates.k:.3f}</p>"
            + _table(
                kin.gates.rows,
                [
                    ("distance_m", "gate (m)", 1),
                    ("gate_time_s", "photocell (s)", 3),
                    ("video_time_s", "video (s)", 3),
                    ("residual_ms", "difference (ms)", 1),
                ],
            )  # fmt: skip
            + "</section>"
        )
    steps = [s.__dict__ for s in kin.steps]
    step_table = _table(steps, [
        ("index", "#", 0), ("side", "side", 0), ("phase", "phase", 0), ("distance_m", "at (m)", 1),
        ("gct_s", "contact (s)", 3), ("flight_s", "flight (s)", 3), ("step_length_m", "step length (m)", 2),
        ("step_freq_hz", "freq (Hz)", 2), ("speed_ms", "speed (m/s)", 2), ("touchdown_dist_m", "TD dist (m)", 2),
        ("trunk_lean_td", "trunk TD", 0), ("shin_td", "shin TD", 0), ("knee_flexion_td", "knee TD", 0),
        ("max_swing_thigh", "thigh lift", 0), ("confidence", "conf", 2),
    ])  # fmt: skip
    split_table = _table(kin.splits, [("distance_m", "distance (m)", 1), ("time_s", "time (s)", 3),
                                      ("segment_time_s", "segment (s)", 3), ("segment_speed_ms", "segment speed (m/s)", 2)])  # fmt: skip
    speed_div = speed_figure(kin).to_html(full_html=False, include_plotlyjs=True)
    angle_div = angle_figure(kin).to_html(full_html=False, include_plotlyjs=False)
    scale = kin.scale.summary()
    calib = "".join(f"<li>{html.escape(src['name'])}: {html.escape(src['detail'])} (±{src['rel_sigma']:.1%})</li>"
                    for src in scale["sources"])  # fmt: skip
    videos = "".join(
        f'<li><a href="{Path(p).name}">{Path(p).name}</a></li>'
        for k, p in result.get("outputs", {}).items()
        if k.startswith("annotated") and str(p).endswith(".mp4")
    )
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body><main>
<h1>{html.escape(title)}</h1><div class="sub">sprintkit {html.escape(result.get("version", ""))} &middot;
{html.escape(result.get("analysed_at", ""))}</div>
<div class="cards">{card_html}</div>
{f"<section><h2>Notes</h2>{warnings}</section>" if warnings else ""}
<section><h2>What to work on</h2>{findings_html}
{f"<h3>Looks good</h3><ul>{good_html}</ul>" if good_html else ""}
<p class="muted">Rules use broad reference ranges for trained sprinters and 2D side-view pose estimation.
Treat findings as prompts to look at the video, especially those with low confidence.</p></section>
<section><h2>Speed</h2>{speed_div}</section>
<section><h2>Splits</h2>{split_table if kin.splits else "<p>-</p>"}</section>
{gates_html}
<section><h2>Velocity profile</h2>{prof_html or "<p>-</p>"}</section>
<section><h2>Steps</h2>{step_table if steps else "<p>No ground contacts detected.</p>"}
<p class="muted">Angles in degrees. Shin + = ankle ahead of knee; trunk + = forward lean; TD dist = foot ahead of hip.</p></section>
<section><h2>Joint angles</h2>{angle_div}</section>
<section><h2>Calibration</h2><ul>{calib}</ul><p class="muted">Scale uncertainty ±{kin.rel_scale_sigma:.1%}
(1 sigma) after all sources.</p>{f"<h3>Videos</h3><ul>{videos}</ul>" if videos else ""}</section>
</main></body></html>"""
    path.write_text(doc, encoding="utf-8")
