"""Ground-contact (touchdown / toe-off) detection from foot kinematics.

Pose models often confuse or merge the left and right foot in side views, so contacts are detected from
whichever foot is lowest, and the side is assigned afterwards (falling back to left/right alternation).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from sprintkit.kinematics.signal import rolling_quantile, runs


@dataclass
class Contact:
    side: str  # 'left', 'right' or '?'
    td_idx: int
    to_idx: int  # first frame after the foot leaves the ground
    partial: bool  # touches the start/end of the usable data, so duration is unknown
    foot_x: float = np.nan  # forward position of the foot during contact (m)


def detect_contacts(
    foot_x: dict[str, np.ndarray],
    foot_low: dict[str, np.ndarray],
    hip_speed: np.ndarray,
    fps: float,
    start_idx: int = 0,
    height_tol_m: float = 0.04,
) -> list[Contact]:
    """
    foot_x:   side -> (T,) forward world position of the front of the foot (m, filtered).
    foot_low: side -> (T,) height of the lowest point of the foot (m, up, common datum, filtered).
    hip_speed: (T,) forward speed (m/s).
    """
    sides = list(foot_low)
    low = np.vstack([foot_low[s] for s in sides])
    xs = np.vstack([foot_x[s] for s in sides])
    with np.errstate(invalid="ignore"):
        pooled = np.nanmin(np.where(np.isfinite(low), low, np.inf), axis=0)
    pooled[~np.isfinite(pooled)] = np.nan
    ground = rolling_quantile(pooled, max(5, int(0.8 * fps)), 0.1)
    jitter = np.nanmedian([np.nanstd(np.diff(v)) for v in low])
    tol = max(height_tol_m, 3 * float(np.nan_to_num(jitter, nan=0.0)))

    grounded = (low - ground) < tol  # (S, T)
    vx = np.vstack([np.gradient(x) * fps for x in xs])
    speed_thr = np.maximum(2.0, 0.5 * np.nan_to_num(hip_speed, nan=0.0))
    still = vx < speed_thr
    side_on = grounded & still & np.isfinite(vx)
    on = side_on.any(axis=0)
    on[:start_idx] = False

    # Forward position of the grounded foot (to split back-to-back contacts of different feet).
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gx = np.nanmean(np.where(side_on, xs, np.nan), axis=0) if side_on.any() else np.full(len(on), np.nan)

    min_len = max(2, round(0.03 * fps))
    merge_gap = max(1, round(0.012 * fps))
    segments: list[list[int]] = []
    for a, b in runs(on):
        cuts = [a]
        for i in range(a + 1, b):
            if np.isfinite(gx[i]) and np.isfinite(gx[i - 1]) and abs(gx[i] - gx[i - 1]) > 0.35:
                cuts.append(i)
        cuts.append(b)
        for s, e in zip(cuts[:-1], cuts[1:], strict=True):
            if (
                segments
                and s - segments[-1][1] <= merge_gap
                and abs(np.nanmedian(gx[s:e]) - np.nanmedian(gx[segments[-1][0] : segments[-1][1]])) < 0.25
            ):
                segments[-1][1] = e
            else:
                segments.append([s, e])

    valid = np.isfinite(pooled)
    contacts: list[Contact] = []
    for a, b in segments:
        if b - a < min_len:
            continue
        frac = side_on[:, a:b].mean(axis=1)
        side = "?"
        if len(sides) == 2 and abs(frac[0] - frac[1]) > 0.3:
            side = sides[int(np.argmax(frac))]
        partial = a <= start_idx or a == 0 or not valid[a - 1] or b >= len(on) or not valid[b]
        contacts.append(Contact(side, a, b, bool(partial), float(np.nanmedian(gx[a:b]))))
    _fill_sides(contacts)
    return contacts


def _fill_sides(contacts: list[Contact]) -> None:
    """Resolve unknown or inconsistent sides assuming feet alternate."""
    known = [i for i, c in enumerate(contacts) if c.side != "?"]
    if not known:
        return
    # Choose the alternation phase that agrees with most confident labels.
    votes = sum(1 if (i % 2 == 0) == (contacts[i].side == "left") else -1 for i in known)
    for i, c in enumerate(contacts):
        c.side = ("left" if i % 2 == 0 else "right") if votes >= 0 else ("right" if i % 2 == 0 else "left")
