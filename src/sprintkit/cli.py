"""Command-line entry point: `sprintkit ...` or `python -m sprintkit ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from sprintkit import __version__
from sprintkit.config import resolve_data_paths

app = typer.Typer(help="Sprint video timing, velocity and technique analysis.", no_args_is_help=True)

DataRootOption = Annotated[
    Optional[Path],
    typer.Option("--data-root", help="Data folder (default: $SPRINTKIT_DATA_ROOT or ~/sprint_data)."),
]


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
