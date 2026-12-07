from pathlib import Path

from typer.testing import CliRunner

from sprintkit import __version__
from sprintkit.cli import app
from sprintkit.config import DATA_ROOT_ENV, resolve_data_paths

runner = CliRunner()


def test_data_root_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / "from_env"))
    assert resolve_data_paths().root == (tmp_path / "from_env").resolve()
    assert resolve_data_paths(tmp_path / "explicit").root == (tmp_path / "explicit").resolve()

    monkeypatch.delenv(DATA_ROOT_ENV)
    assert resolve_data_paths().root == (Path.home() / "sprint_data").resolve()


def test_init_creates_layout(tmp_path):
    result = runner.invoke(app, ["init", "--data-root", str(tmp_path / "data")])
    assert result.exit_code == 0, result.output
    for sub in ("inbox", "library", "outputs"):
        assert (tmp_path / "data" / sub).is_dir()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__
