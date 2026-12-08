"""Locations of user data. Video clips and outputs always live outside the repo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT_ENV = "SPRINTKIT_DATA_ROOT"
DEFAULT_DATA_ROOT = Path("~/sprint_data")


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def inbox(self) -> Path:
        """Drop freshly transferred phone clips here."""
        return self.root / "inbox"

    @property
    def library(self) -> Path:
        """Ingested clips, organised as library/<date>/<clip>/."""
        return self.root / "library"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def profile(self) -> Path:
        """Default athlete profile (height/mass) applied to every analysis."""
        return self.root / "profile.json"

    def ensure(self) -> DataPaths:
        for path in (self.inbox, self.library, self.outputs):
            path.mkdir(parents=True, exist_ok=True)
        return self


def resolve_data_paths(root: str | os.PathLike[str] | None = None) -> DataPaths:
    """Explicit argument > SPRINTKIT_DATA_ROOT env var > ~/sprint_data."""
    chosen = root if root is not None else os.environ.get(DATA_ROOT_ENV) or DEFAULT_DATA_ROOT
    return DataPaths(Path(chosen).expanduser().resolve())
