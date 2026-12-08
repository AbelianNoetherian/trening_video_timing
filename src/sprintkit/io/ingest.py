"""Move clips from the inbox into the dated library and keep a small metadata sidecar."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sprintkit.config import DataPaths
from sprintkit.io.probe import probe_video

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
CLIP_META = "clip.json"


@dataclass
class IngestResult:
    source: Path
    destination: Path | None
    status: str  # 'ingested', 'duplicate', 'error'
    message: str = ""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def is_video(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES


def _clip_date(creation_time: str | None, path: Path) -> str:
    if creation_time:
        try:
            return datetime.fromisoformat(creation_time.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()


def known_hashes(paths: DataPaths) -> dict[str, Path]:
    hashes = {}
    for meta in paths.library.glob(f"*/*/{CLIP_META}"):
        data = json.loads(meta.read_text(encoding="utf-8"))
        hashes[data["sha256"]] = meta.parent / data["file"]
    return hashes


def ingest_file(
    source: Path, paths: DataPaths, move: bool = False, _known: dict | None = None
) -> IngestResult:
    known = known_hashes(paths) if _known is None else _known
    try:
        digest = sha256_file(source)
        if digest in known:
            if move:
                source.unlink()
            return IngestResult(source, known[digest], "duplicate", "already in library")
        info = probe_video(source)
        clip_dir = paths.library / _clip_date(info.creation_time, source) / source.stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        dest = clip_dir / source.name
        (shutil.move if move else shutil.copy2)(str(source), dest)
        meta = {"file": dest.name, "sha256": digest, "original_path": str(source), **info.summary()}
        meta["path"] = str(dest)
        (clip_dir / CLIP_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        known[digest] = dest
        return IngestResult(source, dest, "ingested", "; ".join(info.warnings))
    except Exception as exc:  # noqa: BLE001 - report and continue with other files
        return IngestResult(source, None, "error", str(exc))


def ingest_inbox(paths: DataPaths, move: bool = True) -> list[IngestResult]:
    paths.ensure()
    known = known_hashes(paths)
    return [
        ingest_file(p, paths, move=move, _known=known) for p in sorted(paths.inbox.iterdir()) if is_video(p)
    ]


def list_clips(paths: DataPaths) -> list[Path]:
    """All videos in the library (newest date first) followed by any still in the inbox."""
    library = sorted(
        (p for p in paths.library.glob("*/*/*") if is_video(p)),
        key=lambda p: (p.parent.parent.name, p.name),
        reverse=True,
    )
    inbox = sorted(p for p in paths.inbox.glob("*") if is_video(p)) if paths.inbox.exists() else []
    return library + inbox


def output_dir_for(clip: Path, paths: DataPaths) -> Path:
    """Library clips keep their analysis next to the clip; other clips go to outputs/<stem>."""
    try:
        clip.resolve().relative_to(paths.library)
        return clip.parent / "analysis"
    except ValueError:
        return paths.outputs / clip.stem
