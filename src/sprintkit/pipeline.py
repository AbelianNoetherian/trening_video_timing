"""End-to-end analysis of one clip."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sprintkit import __version__
from sprintkit.context import AnalysisContext
from sprintkit.io.probe import VideoInfo, probe_video
from sprintkit.kinematics.analysis import Kinematics, analyze_kinematics, step_dicts
from sprintkit.pose.backend import PoseBackend, RtmlibBackend
from sprintkit.pose.extract import PoseData, cache_key, default_det_stride, extract_pose
from sprintkit.render.export import write_json, write_steps, write_timeseries
from sprintkit.render.overlay import RenderOptions, render_video
from sprintkit.render.report import write_report
from sprintkit.technique.rules import Finding, assess, findings_to_dicts

Progress = Callable[[str, float], None]
POSE_CACHE = "pose_cache.npz"


@dataclass
class AnalysisResult:
    info: VideoInfo
    pose: PoseData
    kin: Kinematics
    findings: list[Finding]
    out_dir: Path
    outputs: dict[str, str] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)


def _backend_name(ctx: AnalysisContext) -> str:
    m = ctx.models
    return f"{m.quality}|{m.det_model}|{m.pose_model}|{m.det_input_size}|{m.pose_input_size}"


def run_analysis(
    clip: str | Path,
    ctx: AnalysisContext,
    out_dir: str | Path,
    backend: PoseBackend | None = None,
    render: RenderOptions | None = None,
    progress: Progress | None = None,
    use_cache: bool = True,
) -> AnalysisResult:
    """Analyse `clip` with the given context and write all outputs to `out_dir`.
    `render=None` uses default render options; pass RenderOptions(realtime=False, slowmo=False) for no video."""
    progress = progress or (lambda m, f: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress("Reading video", 0.0)
    info = probe_video(clip, ctx.fps)

    hint = (ctx.athlete_hint.frame, ctx.athlete_hint.x, ctx.athlete_hint.y) if ctx.athlete_hint else None
    stride = ctx.models.det_stride or default_det_stride(info.fps)
    name = backend.name if backend is not None else _backend_name(ctx)
    key = cache_key(info, name, stride, ctx.camera_mode, hint, ctx.trim)
    pose = PoseData.load(out / POSE_CACHE, key) if use_cache else None
    if pose is None:
        backend = backend or RtmlibBackend(ctx.models)
        pose = extract_pose(info, backend, ctx.camera_mode, stride, hint, ctx.trim, progress)
        pose.save(out / POSE_CACHE, key)

    progress("Computing kinematics", 0.9)
    kin = analyze_kinematics(pose, info, ctx)
    findings = assess(kin, ctx.resisted)

    outputs: dict[str, str] = {}
    render = render if render is not None else RenderOptions()
    if render.realtime or render.slowmo:
        outputs.update(render_video(info, kin, out, render, lambda m, f: progress(m, 0.9 + 0.09 * f)))

    warnings = list(dict.fromkeys(info.warnings + kin.warnings))
    if pose.other_people_max and ctx.athlete_hint is None:
        warnings.append(
            f"Up to {pose.other_people_max} other people were detected. The athlete was chosen automatically "
            "(the person covering the most ground) - check the video and set an athlete hint if it is wrong."
        )
    metrics = {
        "version": __version__,
        "analysed_at": datetime.now().isoformat(timespec="seconds"),
        "clip": str(Path(clip).resolve()),
        "video": info.summary(),
        "context": ctx.model_dump(mode="json"),
        "camera": {"mode": pose.camera_mode, **pose.camera_stats},
        "pose_backend": pose.backend,
        "summary": kin.summary,
        "timing": kin.timing,
        "start": kin.start.summary(),
        "splits": kin.splits,
        "scale": kin.scale.summary(),
        "scale_rel_sigma_final": round(kin.rel_scale_sigma, 4),
        "gates": kin.gates.summary() if kin.gates else None,
        "velocity_profile": kin.profile,
        "steps": step_dicts(kin),
        "findings": findings_to_dicts(findings),
        "warnings": warnings,
        "outputs": outputs,
    }
    outputs["metrics"] = str(out / "metrics.json")
    outputs["timeseries"] = str(out / "timeseries.csv")
    outputs["steps"] = str(out / "steps.csv")
    outputs["report"] = str(out / "report.html")
    metrics["outputs"] = outputs
    write_json(out / "metrics.json", metrics)
    write_timeseries(out / "timeseries.csv", kin)
    write_steps(out / "steps.csv", kin)
    ctx.save(out / "context.json")
    write_report(out / "report.html", f"Sprint analysis - {Path(clip).name}", metrics, kin, findings)
    progress("Done", 1.0)
    return AnalysisResult(info, pose, kin, findings, out, outputs, metrics)


def load_analysis(
    clip: str | Path, out_dir: str | Path
) -> tuple[VideoInfo, Kinematics, list[Finding], dict] | None:
    """Recompute kinematics from a previous run's pose cache and context (no pose estimation, no writes)."""
    out = Path(out_dir)
    if not (out / POSE_CACHE).exists() or not (out / "context.json").exists():
        return None
    ctx = AnalysisContext.load(out / "context.json")
    pose = PoseData.load(out / POSE_CACHE, None)
    info = probe_video(clip, ctx.fps)
    kin = analyze_kinematics(pose, info, ctx)
    metrics = (
        json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        if (out / "metrics.json").exists()
        else {}
    )
    return info, kin, assess(kin, ctx.resisted), metrics
