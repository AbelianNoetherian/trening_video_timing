"""User-supplied context for an analysis run. Everything is optional; more context = better accuracy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

CameraMode = Literal["auto", "static", "panning"]
GateZero = Literal["movement", "free"]
Quality = Literal["lightweight", "balanced", "performance"]


class AthleteProfile(BaseModel):
    height_m: float | None = Field(None, gt=1.0, lt=2.5, description="Standing height in metres.")
    mass_kg: float | None = Field(None, gt=20, lt=250, description="Body mass, used for force-velocity.")
    name: str | None = None


class TwoPointCalibration(BaseModel):
    """Two pixel points on the running plane a known distance apart (e.g. two lines/cones)."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    distance_m: float = Field(gt=0)
    frame: int = 0
    start_finish: bool = Field(
        False,
        description="Static mode only: p1 is the start line and p2 the finish line, so the torso "
        "crossing of each is timed.",
    )


class Gate(BaseModel):
    distance_m: float = Field(ge=0, description="Gate position measured from the start line.")
    time_s: float = Field(ge=0, description="Time reported by the photocell system.")


class AthleteHint(BaseModel):
    """Point on the athlete in one frame, used when several people are in view."""

    frame: int = Field(ge=0)
    x: float
    y: float


class ModelConfig(BaseModel):
    quality: Quality = "balanced"
    det_model: str | None = Field(None, description="Local path or URL to a YOLOX ONNX detector.")
    det_input_size: tuple[int, int] | None = None
    pose_model: str | None = Field(None, description="Local path or URL to an RTMPose Halpe26 ONNX model.")
    pose_input_size: tuple[int, int] | None = Field(None, description="(width, height) of the pose model.")
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    det_stride: int | None = Field(
        None, ge=1, description="Run the detector every N frames (default: about 60 detections/s)."
    )


class AnalysisContext(BaseModel):
    fps: float | None = Field(None, gt=0, description="Real capture fps; overrides metadata.")
    camera_mode: CameraMode = "auto"
    distance_m: float | None = Field(
        None,
        gt=0,
        description="Rep distance from the start (e.g. 60). Used to time the finish and check scale.",
    )
    athlete: AthleteProfile = Field(default_factory=AthleteProfile)
    calibration: TwoPointCalibration | None = None
    gates: list[Gate] = Field(default_factory=list)
    gate_zero: GateZero = Field(
        "movement",
        description="'movement': photocell time 0 = athlete's first movement (e.g. start pad / first beam at "
        "0 m). 'free': unknown sync, the time offset is fitted (needs >= 3 gates).",
    )
    trust_gates: bool = Field(False, description="Pin the distance curve exactly to the photocell splits.")
    start_frame: int | None = Field(None, ge=0, description="Manual override of the first-movement frame.")
    start_offset_m: float | None = Field(
        None,
        ge=0,
        le=3,
        description="How far the hip is behind the start line in the set position (m). "
        "Default: estimated from the front foot / hands.",
    )
    athlete_hint: AthleteHint | None = None
    resisted: bool = Field(False, description="Sled/resisted sprint - disables force-velocity profiling.")
    trim: tuple[int, int] | None = Field(None, description="Analyse only frames [start, end).")
    models: ModelConfig = Field(default_factory=ModelConfig)
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> AnalysisContext:
        if self.trim and self.trim[1] <= self.trim[0]:
            raise ValueError("trim end must be after trim start")
        dists = [g.distance_m for g in self.gates]
        if dists != sorted(dists) or len(set(dists)) != len(dists):
            raise ValueError("gates must have increasing, unique distances")
        return self

    @classmethod
    def load(cls, path: str | Path) -> AnalysisContext:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2, exclude_defaults=True), encoding="utf-8")


def parse_gates(text: str) -> list[Gate]:
    """Parse '10:1.85, 20:3.02' (distance:time pairs)."""
    gates = []
    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        dist, _, time = item.partition(":")
        gates.append(Gate(distance_m=float(dist), time_s=float(time)))
    return gates
