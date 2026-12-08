"""Rule-based technique assessment.

Each rule compares a per-phase median of a step metric against a reference band and returns a finding
with a plain-language explanation, coaching cues and drills. Bands are intentionally broad: they are
typical values for trained sprinters gathered from coaching literature, not hard limits.

Sources for the reference ranges (approximate):
* Trunk lean by phase - Athletics Australia sprint coaching material (30-45 deg to 10 m, 15-25 deg to
  30 m, near upright at top speed).
* Shin angle at touchdown - Miyashiro et al. (top speed: ankle about 5 deg ahead of knee); negative shin
  angles (forward lean) during early acceleration - e.g. Nagahara et al. / von Lieres und Wilkau et al.
* Touchdown distance, ground contact time, thigh lift, vertical oscillation - Mann & Murphy, Haugen et al.
* Mono-exponential velocity model and force-velocity profile - Samozino et al. 2016 / Morin et al.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from sprintkit.kinematics.analysis import Kinematics, Step

SEVERITY_ORDER = {"major": 0, "moderate": 1, "minor": 2, "info": 3, "good": 4}
PHASE_LABEL = {"acceleration": "Acceleration", "transition": "Transition", "max_velocity": "Top speed"}


@dataclass
class Finding:
    id: str
    title: str
    phase: str
    metric: str
    value: float | None
    expected: str
    severity: str  # major | moderate | minor | info | good
    confidence: str  # high | medium | low
    explanation: str
    cues: list[str] = field(default_factory=list)
    drills: list[str] = field(default_factory=list)
    n_steps: int = 0


def _phase_values(steps: list[Step], phase: str, attr: str, min_conf: float = 0.35) -> np.ndarray:
    vals = [
        getattr(s, attr)
        for s in steps
        if s.phase == phase and not s.partial and s.confidence >= min_conf and getattr(s, attr) is not None
    ]
    return np.array(vals, dtype=float)


def _confidence(kin: Kinematics, n: int, needs_fps: float = 0) -> str:
    px = kin.summary.get("athlete_height_px") or 0
    score = 0
    score += 2 if px >= 250 else 1 if px >= 150 else 0
    score += 2 if n >= 3 else 1 if n >= 2 else 0
    if needs_fps and kin.fps < needs_fps:
        score -= 2
    return "high" if score >= 4 else "medium" if score >= 2 else "low"


def _band(
    kin: Kinematics,
    findings: list[Finding],
    *,
    id: str,
    title: str,
    phase: str,
    attr: str,
    lo: float | None,
    hi: float | None,
    unit: str,
    low_msg: tuple[str, str, list[str], list[str]] | None,
    high_msg: tuple[str, str, list[str], list[str]] | None,
    good_msg: str,
    needs_fps: float = 0,
    major_margin: float | None = None,
) -> None:
    vals = _phase_values(kin.steps, phase, attr)
    if len(vals) == 0:
        return
    value = float(np.median(vals))
    if lo is None:
        expected = f"<= {hi:g} {unit}"
    elif hi is None:
        expected = f">= {lo:g} {unit}"
    else:
        expected = f"{lo:g} to {hi:g} {unit}"
    conf = _confidence(kin, len(vals), needs_fps)
    msg = None
    dev = 0.0
    if lo is not None and value < lo and low_msg:
        msg, dev = low_msg, lo - value
    elif hi is not None and value > hi and high_msg:
        msg, dev = high_msg, value - hi
    if msg is None:
        findings.append(
            Finding(
                id, title, phase, attr, round(value, 3), expected, "good", conf, good_msg, n_steps=len(vals)
            )
        )
        return
    severity = "moderate"
    if major_margin is not None:
        severity = "major" if dev >= major_margin else "moderate" if dev >= major_margin / 2 else "minor"
    label, explanation, cues, drills = msg
    findings.append(
        Finding(
            id,
            f"{title}: {label}",
            phase,
            attr,
            round(value, 3),
            expected,
            severity,
            conf,
            explanation,
            cues,
            drills,
            len(vals),
        )
    )


def assess(kin: Kinematics, resisted: bool = False) -> list[Finding]:
    f: list[Finding] = []
    # --- trunk lean at touchdown
    _band(
        kin, f, id="trunk_acc", title="Trunk lean (acceleration)", phase="acceleration", attr="trunk_lean_td",
        lo=25, hi=55, unit="deg", major_margin=15,
        low_msg=("too upright", "You rise too early. An upright trunk in the first 10 m points the push "
                 "upwards instead of backwards and limits horizontal force.",
                 ["Push the ground back, not down", "Stay low and let the body rise gradually over 8-10 steps"],
                 ["Wall drives (45 deg)", "Sled pushes / heavy sled sprints", "Falling starts"]),
        high_msg=("excessive lean", "Leaning further than the legs can support usually leads to stumbling "
                  "steps or very short first contacts.",
                  ["Lean from the ankles with a straight line head-to-heel"], ["Wall drives", "Push-up starts"]),
        good_msg="Good forward body angle in the acceleration.",
    )  # fmt: skip
    _band(
        kin, f, id="trunk_trans", title="Trunk lean (transition)", phase="transition", attr="trunk_lean_td",
        lo=8, hi=30, unit="deg", major_margin=12,
        low_msg=("rising too fast", "The trunk is already near upright in the transition phase - the "
                 "acceleration is cut short.", ["Rise gradually - 'like a plane taking off'"],
                 ["Build-up sprints with cones every 5 m", "Resisted sprints (light sled, 10% body mass)"]),
        high_msg=("staying too low", "Staying very low beyond 15-20 m can limit stride length and turnover.",
                  ["Let the hips come up as speed builds"], ["Wicket runs (rising spacing)"]),
        good_msg="Gradual rise through the transition.",
    )  # fmt: skip
    _band(
        kin, f, id="trunk_max", title="Posture (top speed)", phase="max_velocity", attr="trunk_lean_td",
        lo=-3, hi=10, unit="deg", major_margin=8,
        low_msg=("leaning back", "Leaning back at top speed puts the foot further in front of the body "
                 "(braking) and shifts mechanics to the back side.",
                 ["Run tall with the hips high and the chest slightly forward", "Eyes on the finish"],
                 ["A-skips", "Wicket runs", "Dribbles"]),
        high_msg=("leaning forward", "A forward lean at top speed usually means sitting in the hips or "
                  "bending at the waist - both cut the time available for front-side mechanics.",
                  ["Tall posture - 'stack' shoulders over hips"], ["A-march / A-skip", "Tall wicket runs"]),
        good_msg="Tall posture at top speed.",
    )  # fmt: skip
    # --- shin angle at touchdown
    _band(
        kin, f, id="shin_acc", title="Shin angle at touchdown (acceleration)", phase="acceleration",
        attr="shin_td", lo=None, hi=5, unit="deg (+ = ankle ahead of knee)", major_margin=12,
        low_msg=None,
        high_msg=("foot landing in front", "In the acceleration the shin should lean forward at touchdown so "
                  "the foot lands under or behind the knee and pushes backwards. Landing with the ankle ahead "
                  "of the knee brakes every step.",
                  ["Step down and back - 'piston' action", "Shin angle parallel to the trunk"],
                  ["Wall drives", "Ankle-dorsiflexed marches", "Sled sprints"]),
        good_msg="Positive shin angles - the foot lands under or behind the knee.",
    )  # fmt: skip
    _band(
        kin, f, id="shin_max", title="Shin angle at touchdown (top speed)", phase="max_velocity",
        attr="shin_td", lo=-8, hi=12, unit="deg (+ = ankle ahead of knee)", major_margin=10,
        low_msg=None,
        high_msg=("reaching / casting the foot", "The lower leg is reaching out in front at touchdown. "
                  "This braking 'casting' pattern increases ground contact time.",
                  ["Strike down and back under the hips", "'Step over the opposite knee'"],
                  ["Straight-leg bounds", "A-skips with active foot strike", "Wicket runs"]),
        good_msg="Near-vertical shin at touchdown.",
    )  # fmt: skip
    # --- touchdown distance
    _band(
        kin, f, id="td_acc", title="Touchdown distance (acceleration)", phase="acceleration",
        attr="touchdown_dist_m", lo=None, hi=0.15, unit="m ahead of hip", major_margin=0.15,
        low_msg=None,
        high_msg=("overstriding", "The foot lands well in front of the hips during the acceleration, "
                  "producing a braking force on every contact.",
                  ["Push, don't reach", "Quick, powerful steps that land under the hips"],
                  ["Wall drives", "Sled sprints", "Acceleration wickets (short spacing)"]),
        good_msg="Feet land close to under the hips during acceleration.",
    )  # fmt: skip
    _band(
        kin, f, id="td_max", title="Touchdown distance (top speed)", phase="max_velocity",
        attr="touchdown_dist_m", lo=None, hi=0.45, unit="m ahead of hip", major_margin=0.15,
        low_msg=None,
        high_msg=("overstriding", "At top speed the foot lands far in front of the hips. Elite sprinters "
                  "land roughly 0.3-0.4 m ahead of the centre of mass.",
                  ["Front-side mechanics: knee up, then strike down and back"],
                  ["Wicket runs", "Fast-leg drill", "A-runs"]),
        good_msg="Touchdown distance within the typical range.",
    )  # fmt: skip
    # --- ground contact time
    _band(
        kin, f, id="gct_max", title="Ground contact time (top speed)", phase="max_velocity", attr="gct_s",
        lo=None, hi=0.12, unit="s", major_margin=0.03, needs_fps=100,
        low_msg=None,
        high_msg=("long contacts", "Long contacts at top speed usually come from a soft ankle/knee or "
                  "landing in front of the body.",
                  ["Stiff ankle - 'hot ground'", "Land on the ball of the foot under the hips"],
                  ["Pogo jumps", "Ankling", "Hurdle hops", "Straight-leg bounds"]),
        good_msg="Short ground contacts at top speed.",
    )  # fmt: skip
    # --- thigh lift
    _band(
        kin, f, id="thigh_max", title="Thigh lift (top speed)", phase="max_velocity", attr="max_swing_thigh",
        lo=60, hi=None, unit="deg from vertical", major_margin=15,
        low_msg=("low knee drive", "The swing thigh does not come high enough, which shortens the time to "
                 "accelerate the leg down into the ground (back-side dominant mechanics).",
                 ["Drive the knee up and forward", "Heel up under the hips on recovery"],
                 ["A-skips", "High-knee wicket runs", "Hip-flexor strength (band marches)"]),
        high_msg=None,
        good_msg="Good knee drive at top speed.",
    )  # fmt: skip
    # --- vertical oscillation
    _band(
        kin, f, id="osc_max", title="Vertical hip oscillation (top speed)", phase="max_velocity",
        attr="hip_vertical_range_m", lo=None, hi=0.10, unit="m per step", major_margin=0.05,
        low_msg=None,
        high_msg=("bouncing", "The hips move up and down a lot per step - force is going vertically "
                  "instead of horizontally.",
                  ["Run 'through' the ground, not over it", "Keep the hips level"],
                  ["Wicket runs", "Fast-leg drill"]),
        good_msg="Stable hip height at top speed.",
    )  # fmt: skip
    _asymmetry(kin, f)
    _velocity_findings(kin, f, resisted)
    f.sort(key=lambda x: (SEVERITY_ORDER[x.severity], x.phase))
    return f


def _asymmetry(kin: Kinematics, f: list[Finding]) -> None:
    for attr, label, unit in (("gct_s", "ground contact time", "s"), ("step_length_m", "step length", "m")):
        left = [
            getattr(s, attr) for s in kin.steps if s.side == "left" and getattr(s, attr) and not s.partial
        ]
        right = [
            getattr(s, attr) for s in kin.steps if s.side == "right" and getattr(s, attr) and not s.partial
        ]
        if len(left) < 2 or len(right) < 2:
            continue
        lm, rm = float(np.median(left)), float(np.median(right))
        asym = abs(lm - rm) / ((lm + rm) / 2)
        conf = "low" if kin.fps < 100 and attr == "gct_s" else _confidence(kin, min(len(left), len(right)))
        if asym > 0.08:
            f.append(
                Finding(
                    f"asym_{attr}",
                    f"Left/right asymmetry in {label}",
                    "all",
                    attr,
                    round(asym, 3),
                    "< 8 %",
                    "moderate" if asym < 0.15 else "major",
                    conf,
                    f"Left {lm:.3f} {unit} vs right {rm:.3f} {unit}. Asymmetry can come from a strength or "
                    "mobility imbalance, a previous injury, or simply tracking errors - check the video.",
                    ["Film again to confirm before acting on it"],
                    ["Single-leg bounding / hops", "Single-leg strength (split squats, step-ups)"],
                    min(len(left), len(right)),
                )  # fmt: skip
            )


def _velocity_findings(kin: Kinematics, f: list[Finding], resisted: bool) -> None:
    p = kin.profile
    if p.get("max_accel_ms2") and not resisted:
        a = p["max_accel_ms2"]
        if a < 5.0:
            f.append(
                Finding(
                    "accel_capacity",
                    "Acceleration capacity",
                    "acceleration",
                    "max_accel_ms2",
                    a,
                    ">= 5 m/s^2 (trained)",
                    "moderate",
                    "medium",
                    f"The initial acceleration ({a:.1f} m/s^2, time constant {p['tau_s']:.2f} s) is low. This "
                    "is mainly horizontal force (F0) and push-off technique.",
                    ["Aggressive first 3 steps", "Push the ground back"],
                    ["Heavy sled sprints", "Hill sprints", "Hip-extension strength (hip thrusts)"],
                )  # fmt: skip
            )
    t, v = kin.t, kin.speed
    ok = np.isfinite(v)
    if ok.sum() > 10:
        i_max = int(np.nanargmax(np.where(ok, v, -np.inf)))
        tail = v[i_max:][np.isfinite(v[i_max:])]
        if len(tail) and t[np.flatnonzero(ok)[-1]] - t[i_max] > 1.0:
            drop = 1 - tail[-1] / v[i_max]
            if drop > 0.04:
                f.append(
                    Finding(
                        "speed_drop",
                        "Speed maintenance",
                        "max_velocity",
                        "speed_drop",
                        round(float(drop), 3),
                        "< 4 % after top speed",
                        "minor" if drop < 0.08 else "moderate",
                        "medium",
                        f"Speed drops by {drop:.0%} after the peak within the clip. Normal over long distances, "
                        "but in short reps it points to relaxation or speed-endurance limits.",
                        ["Stay relaxed at top speed - loose face and shoulders"],
                        ["Flying 20-30 m with full recovery", "Speed-endurance runs (80-150 m)"],
                    )  # fmt: skip
                )


def findings_to_dicts(findings: list[Finding]) -> list[dict]:
    return [asdict(x) for x in findings]


def top_priorities(findings: list[Finding], n: int = 3) -> list[Finding]:
    issues = [x for x in findings if x.severity in ("major", "moderate", "minor") and x.confidence != "low"]
    return issues[:n]
