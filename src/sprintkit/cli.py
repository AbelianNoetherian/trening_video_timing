"""Command-line entry point: `sprintkit ...` or `python -m sprintkit ...`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer

from sprintkit import __version__
from sprintkit.config import DataPaths, resolve_data_paths

app = typer.Typer(help="Sprint video timing, velocity and technique analysis.", no_args_is_help=True)

DataRootOption = Annotated[
    Optional[Path],
    typer.Option("--data-root", help="Data folder (default: $SPRINTKIT_DATA_ROOT or ~/sprint_data)."),
]


def resolve_clip(clip: str, paths: DataPaths) -> Path:
    """A file path, or the name/stem of a clip in the library or inbox."""
    p = Path(clip).expanduser()
    if p.is_file():
        return p.resolve()
    from sprintkit.io.ingest import list_clips

    matches = [c for c in list_clips(paths) if clip in (c.name, c.stem)]
    if not matches:
        raise typer.BadParameter(f"No clip '{clip}' found (not a file, and not in {paths.root}).")
    return matches[0]


def load_profile(paths: DataPaths) -> dict:
    return json.loads(paths.profile.read_text(encoding="utf-8")) if paths.profile.exists() else {}


@app.command()
def version() -> None:
    """Print the sprintkit version."""
    typer.echo(__version__)


@app.command()
def init(data_root: DataRootOption = None) -> None:
    """Create the data folder layout (inbox/, library/, outputs/)."""
    paths = resolve_data_paths(data_root).ensure()
    typer.echo(f"Data root: {paths.root}")
    typer.echo(f"Copy clips from the phone (DCIM/Camera) into: {paths.inbox}")


@app.command()
def ingest(
    data_root: DataRootOption = None,
    copy: Annotated[
        bool, typer.Option("--copy", help="Copy instead of moving files out of the inbox.")
    ] = False,
) -> None:
    """Move clips from inbox/ into library/<date>/<clip>/ (duplicates are skipped)."""
    from sprintkit.io.ingest import ingest_inbox

    paths = resolve_data_paths(data_root)
    results = ingest_inbox(paths, move=not copy)
    if not results:
        typer.echo(f"No videos in {paths.inbox}")
    for r in results:
        typer.echo(f"[{r.status}] {r.source.name} -> {r.destination or ''}")
        if r.message:
            typer.echo(f"    {r.message}")


@app.command("list")
def list_cmd(data_root: DataRootOption = None) -> None:
    """List clips in the library and inbox, and whether they have been analysed."""
    from sprintkit.io.ingest import list_clips, output_dir_for

    paths = resolve_data_paths(data_root)
    for clip in list_clips(paths):
        done = (output_dir_for(clip, paths) / "metrics.json").exists()
        typer.echo(f"{'*' if done else ' '} {clip.stem:30s} {clip}")


@app.command()
def probe(
    clip: str,
    fps: Annotated[Optional[float], typer.Option(help="Override the capture frame rate.")] = None,
    data_root: DataRootOption = None,
) -> None:
    """Show frame rate, timing source and warnings for a clip."""
    from sprintkit.io.probe import probe_video

    info = probe_video(resolve_clip(clip, resolve_data_paths(data_root)), fps)
    typer.echo(json.dumps(info.summary(), indent=2))


@app.command()
def profile(
    height: Annotated[Optional[float], typer.Option(help="Your height in metres.")] = None,
    mass: Annotated[Optional[float], typer.Option(help="Your body mass in kg.")] = None,
    data_root: DataRootOption = None,
) -> None:
    """Save default athlete height/mass used by every analysis."""
    paths = resolve_data_paths(data_root).ensure()
    data = load_profile(paths)
    if height is not None:
        data["height_m"] = height
    if mass is not None:
        data["mass_kg"] = mass
    paths.profile.write_text(json.dumps(data, indent=2), encoding="utf-8")
    typer.echo(json.dumps(data))


def _floats(text: str, n: int, name: str) -> list[float]:
    vals = [float(v) for v in text.replace(";", ",").split(",")]
    if len(vals) != n:
        raise typer.BadParameter(f"{name} needs {n} comma-separated numbers")
    return vals


@app.command()
def analyze(
    clip: Annotated[str, typer.Argument(help="Video file, or a clip name from the library.")],
    distance: Annotated[
        Optional[float], typer.Option(help="Rep distance in metres (times the finish).")
    ] = None,
    height: Annotated[
        Optional[float], typer.Option(help="Athlete height (m). Default: saved profile.")
    ] = None,
    mass: Annotated[Optional[float], typer.Option(help="Athlete mass (kg).")] = None,
    fps: Annotated[Optional[float], typer.Option(help="Real capture fps (overrides metadata).")] = None,
    mode: Annotated[str, typer.Option(help="Camera mode: auto, static or panning.")] = "auto",
    gates: Annotated[
        Optional[str], typer.Option(help="Photocell splits 'dist:time,...', e.g. '0:0,10:1.85,20:2.98'.")
    ] = None,
    gate_zero: Annotated[
        str, typer.Option(help="'movement' (gate time 0 = first movement) or 'free' (fit the offset).")
    ] = "movement",
    trust_gates: Annotated[bool, typer.Option(help="Pin the distance curve to the gate splits.")] = False,
    calib: Annotated[
        Optional[str], typer.Option(help="Two-point calibration 'x1,y1,x2,y2,metres' (pixel coordinates).")
    ] = None,
    calib_frame: Annotated[int, typer.Option(help="Frame the calibration points were picked on.")] = 0,
    lines: Annotated[
        bool, typer.Option(help="Static camera: the calibration points are the start and finish lines.")
    ] = False,
    start_frame: Annotated[Optional[int], typer.Option(help="Manual first-movement frame.")] = None,
    start_offset: Annotated[
        Optional[float], typer.Option(help="Hip distance behind the start line in the set position (m).")
    ] = None,
    hint: Annotated[
        Optional[str], typer.Option(help="Athlete position 'frame,x,y' if several people.")
    ] = None,
    trim: Annotated[Optional[str], typer.Option(help="Analyse frames 'start,end' only.")] = None,
    resisted: Annotated[bool, typer.Option(help="Sled / resisted sprint.")] = False,
    quality: Annotated[
        str, typer.Option(help="Model size: lightweight, balanced or performance.")
    ] = "balanced",
    det_model: Annotated[Optional[str], typer.Option(help="Custom YOLOX ONNX path/URL.")] = None,
    pose_model: Annotated[Optional[str], typer.Option(help="Custom RTMPose Halpe26 ONNX path/URL.")] = None,
    pose_input: Annotated[Optional[str], typer.Option(help="Pose model input 'width,height'.")] = None,
    device: Annotated[str, typer.Option(help="cpu, cuda or mps.")] = "cpu",
    context: Annotated[
        Optional[Path], typer.Option(help="JSON context file (CLI options override it).")
    ] = None,
    out: Annotated[Optional[Path], typer.Option(help="Output folder.")] = None,
    video: Annotated[bool, typer.Option(help="Render the annotated videos.")] = True,
    cache: Annotated[bool, typer.Option(help="Reuse cached pose estimation.")] = True,
    data_root: DataRootOption = None,
) -> None:
    """Analyse a sprint clip: timing, velocity curve, steps, joint angles, technique feedback."""
    from sprintkit.context import AnalysisContext, AthleteHint, TwoPointCalibration, parse_gates
    from sprintkit.io.ingest import output_dir_for
    from sprintkit.pipeline import run_analysis
    from sprintkit.render.overlay import RenderOptions

    paths = resolve_data_paths(data_root)
    path = resolve_clip(clip, paths)
    data = json.loads(context.read_text(encoding="utf-8")) if context else {}
    athlete = {**load_profile(paths), **data.get("athlete", {})}
    if height is not None:
        athlete["height_m"] = height
    if mass is not None:
        athlete["mass_kg"] = mass
    data["athlete"] = athlete
    data.setdefault("models", {})
    overrides = {
        "distance_m": distance, "fps": fps, "start_frame": start_frame, "start_offset_m": start_offset, "camera_mode": None if mode == "auto" else mode,
        "trust_gates": trust_gates or None, "resisted": resisted or None,
    }  # fmt: skip
    data.update({k: v for k, v in overrides.items() if v is not None})
    if gates:
        data["gates"] = [g.model_dump() for g in parse_gates(gates)]
        data["gate_zero"] = gate_zero
    if calib:
        x1, y1, x2, y2, metres = _floats(calib, 5, "--calib")
        data["calibration"] = TwoPointCalibration(
            p1=(x1, y1), p2=(x2, y2), distance_m=metres, frame=calib_frame, start_finish=lines
        ).model_dump()
    if hint:
        f, x, y = _floats(hint, 3, "--hint")
        data["athlete_hint"] = AthleteHint(frame=int(f), x=x, y=y).model_dump()
    if trim:
        a, b = _floats(trim, 2, "--trim")
        data["trim"] = (int(a), int(b))
    models = data["models"]
    models.update({"quality": quality, "device": device})
    if det_model:
        models["det_model"] = det_model
    if pose_model:
        models["pose_model"] = pose_model
    if pose_input:
        models["pose_input_size"] = tuple(int(v) for v in _floats(pose_input, 2, "--pose-input"))
    ctx = AnalysisContext.model_validate(data)

    out_dir = out or output_dir_for(path, paths)
    last = {"msg": None, "pct": -10}

    def progress(msg: str, frac: float) -> None:
        pct = int(frac * 100)
        if msg != last["msg"] or pct >= last["pct"] + 10:
            typer.echo(f"  {pct:3d}%  {msg}", err=True)
            last.update(msg=msg, pct=pct)

    render = RenderOptions() if video else RenderOptions(realtime=False, slowmo=False)
    result = run_analysis(path, ctx, out_dir, render=render, progress=progress, use_cache=cache)
    _print_result(result.metrics)
    typer.echo(f"\nReport: {result.outputs['report']}")


def _print_result(m: dict) -> None:
    s, tm = m["summary"], m["timing"]
    typer.echo(f"\n{Path(m['clip']).name}: {m['video']['fps']:.0f} fps, {m['camera']['mode']} camera")
    typer.echo(
        f"Top speed: {s['top_speed_ms']:.2f} ± {s['top_speed_ci95_ms']:.2f} m/s ({s['top_speed_kmh']} km/h)"
    )
    if tm.get("total_time_s") is not None:
        typer.echo(f"Time {tm['distance_m']:g} m: {tm['total_time_s']:.3f} ± {tm['total_time_ci95_s']:.3f} s")
    for sp in m["splits"]:
        typer.echo(f"  {sp['distance_m']:5.1f} m  {sp['time_s']:6.3f} s")
    issues = [f for f in m["findings"] if f["severity"] not in ("good", "info")]
    if issues:
        typer.echo("Work on:")
        for f in issues[:5]:
            typer.echo(f"  - [{f['severity']}, {f['confidence']} confidence] {f['title']}")
    for w in m["warnings"]:
        typer.echo(f"! {w}")


@app.command("app")
def app_cmd(data_root: DataRootOption = None) -> None:
    """Open the browser UI (Streamlit)."""
    import os

    env = dict(os.environ)
    if data_root:
        env["SPRINTKIT_DATA_ROOT"] = str(data_root)
    ui = Path(__file__).with_name("ui.py")
    raise typer.Exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(ui), "--server.maxUploadSize", "4096"], env=env
        )
    )
