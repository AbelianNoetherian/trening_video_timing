"""Person tracking across detection frames and selection of the sprinting athlete."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    id: int
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)

    def predict(self, frame: int) -> np.ndarray:
        last = self.boxes[-1][:4]
        if len(self.frames) < 2:
            return last
        span = self.frames[-1] - self.frames[-2]
        velocity = (self.boxes[-1][:4] - self.boxes[-2][:4]) / max(span, 1)
        return last + velocity * (frame - self.frames[-1])

    @property
    def heights(self) -> np.ndarray:
        return np.array([b[3] - b[1] for b in self.boxes])

    def centers(self) -> np.ndarray:
        b = np.array(self.boxes)
        return np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _match_cost(pred: np.ndarray, box: np.ndarray) -> float | None:
    overlap = iou(pred, box)
    height = max(pred[3] - pred[1], box[3] - box[1], 1.0)
    dist = np.hypot((pred[0] + pred[2] - box[0] - box[2]) / 2, (pred[1] + pred[3] - box[1] - box[3]) / 2)
    size_ratio = (box[3] - box[1]) / max(pred[3] - pred[1], 1.0)
    if overlap < 0.1 and dist > 0.6 * height or not 0.5 < size_ratio < 2.0:
        return None
    return (1 - overlap) + dist / height + abs(np.log(size_ratio))


def drop_contained(boxes: np.ndarray, frac: float = 0.7) -> np.ndarray:
    """Remove boxes lying mostly inside a larger box (partial duplicate detections of one person)."""
    if len(boxes) < 2:
        return boxes
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    for i in range(len(boxes)):
        contained = False
        for j in range(len(boxes)):
            if i == j or area[j] <= area[i]:
                continue
            x1, y1 = max(boxes[i, 0], boxes[j, 0]), max(boxes[i, 1], boxes[j, 1])
            x2, y2 = min(boxes[i, 2], boxes[j, 2]), min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if inter > frac * area[i]:
                contained = True
                break
        if not contained:
            keep.append(i)
    return boxes[keep]


def track_detections(detections: dict[int, np.ndarray], max_gap_frames: int) -> list[Track]:
    """Greedy constant-velocity tracker. `detections` maps frame index -> (N, 5) boxes."""
    tracks: list[Track] = []
    active: list[Track] = []
    for frame in sorted(detections):
        boxes = drop_contained(np.asarray(detections[frame]).reshape(-1, 5))
        active = [t for t in active if frame - t.frames[-1] <= max_gap_frames]
        pairs = []
        for ti, track in enumerate(active):
            pred = track.predict(frame)
            for bi, box in enumerate(boxes):
                cost = _match_cost(pred, box)
                if cost is not None:
                    pairs.append((cost, ti, bi))
        used_t, used_b = set(), set()
        for _, ti, bi in sorted(pairs):
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            active[ti].frames.append(frame)
            active[ti].boxes.append(boxes[bi])
        for bi, box in enumerate(boxes):
            if bi not in used_b:
                track = Track(id=len(tracks), frames=[frame], boxes=[box])
                tracks.append(track)
                active.append(track)
    return tracks


def _to_reference(points: np.ndarray, frames: list[int], cumulative: np.ndarray | None) -> np.ndarray:
    """Map image points of the given frames into the coordinate system of frame 0."""
    if cumulative is None:
        return points
    out = np.empty_like(points)
    for i, (pt, f) in enumerate(zip(points, frames, strict=True)):
        m = cumulative[f]  # maps frame-0 coords -> frame-f coords
        a, t = m[:, :2], m[:, 2]
        out[i] = np.linalg.solve(a, pt - t)
    return out


def track_score(track: Track, cumulative: np.ndarray | None) -> float:
    if len(track.frames) < 3:
        return 0.0
    ref = _to_reference(track.centers(), track.frames, cumulative)
    travel = np.ptp(ref[:, 0])
    size = float(np.median(track.heights))
    return (travel / max(size, 1.0) + 0.5) * len(track.frames) * np.sqrt(size)


def _box_at(track: Track, frame: int) -> np.ndarray | None:
    try:
        return track.boxes[track.frames.index(frame)]
    except ValueError:
        return None


def merge_fragments(main: Track, tracks: list[Track], max_gap_frames: int, max_overlap: int = 10) -> Track:
    """Join tracks that continue the main track after short losses (occlusion, missed detections) or that
    overlap its end/beginning by a few frames (the tracker briefly followed a duplicate detection)."""
    merged = Track(id=main.id, frames=list(main.frames), boxes=list(main.boxes))
    used = {main.id}
    changed = True
    while changed:
        changed = False
        for track in sorted(tracks, key=lambda tr: -len(tr.frames)):
            if track.id in used or len(track.frames) < 2:
                continue
            gap_after = track.frames[0] - merged.frames[-1]
            gap_before = merged.frames[0] - track.frames[-1]
            if -max_overlap <= gap_after <= max_gap_frames and track.frames[-1] > merged.frames[-1]:
                ref = _box_at(merged, track.frames[0]) if gap_after <= 0 else merged.predict(track.frames[0])
                ref = merged.predict(track.frames[0]) if ref is None else ref
                if _match_cost(ref, track.boxes[0]) is not None:
                    keep = [i for i, f in enumerate(track.frames) if f > merged.frames[-1]]
                    merged.frames += [track.frames[i] for i in keep]
                    merged.boxes += [track.boxes[i] for i in keep]
                    used.add(track.id)
                    changed = True
            elif -max_overlap <= gap_before <= max_gap_frames and track.frames[0] < merged.frames[0]:
                ref = _box_at(track, merged.frames[0]) if gap_before <= 0 else track.predict(merged.frames[0])
                ref = track.predict(merged.frames[0]) if ref is None else ref
                if _match_cost(ref, merged.boxes[0]) is not None:
                    keep = [i for i, f in enumerate(track.frames) if f < merged.frames[0]]
                    merged.frames = [track.frames[i] for i in keep] + merged.frames
                    merged.boxes = [track.boxes[i] for i in keep] + merged.boxes
                    used.add(track.id)
                    changed = True
    return merged


def select_athlete(
    tracks: list[Track],
    cumulative: np.ndarray | None,
    max_gap_frames: int,
    hint: tuple[int, float, float] | None = None,
) -> Track | None:
    """Pick the athlete: the person travelling furthest (in body heights) for longest, or the track
    nearest a user hint (frame, x, y)."""
    if not tracks:
        return None
    if hint is not None:
        frame, x, y = hint

        def hint_dist(track: Track) -> float:
            k = int(np.argmin(np.abs(np.array(track.frames) - frame)))
            b = track.boxes[k]
            inside = b[0] <= x <= b[2] and b[1] <= y <= b[3]
            return abs(track.frames[k] - frame) + (0 if inside else 1e6 + np.hypot(x - b[0], y - b[1]))

        main = min(tracks, key=hint_dist)
    else:
        main = max(tracks, key=lambda t: track_score(t, cumulative))
    return merge_fragments(main, tracks, max_gap_frames)


def interpolate_boxes(track: Track, n_frames: int, max_gap_frames: int) -> np.ndarray:
    """Per-frame athlete box (NaN where unknown), linearly interpolated between detections."""
    out = np.full((n_frames, 4), np.nan)
    frames = np.array(track.frames)
    boxes = np.array([b[:4] for b in track.boxes])
    order = np.argsort(frames)
    frames, boxes = frames[order], boxes[order]
    for f, b in zip(frames, boxes, strict=True):
        out[f] = b
    pairs = zip(
        zip(frames[:-1], boxes[:-1], strict=True), zip(frames[1:], boxes[1:], strict=True), strict=True
    )
    for (f0, b0), (f1, b1) in pairs:
        if 1 < f1 - f0 <= max_gap_frames:
            w = (np.arange(f0 + 1, f1) - f0)[:, None] / (f1 - f0)
            out[f0 + 1 : f1] = b0 * (1 - w) + b1 * w
    return out
