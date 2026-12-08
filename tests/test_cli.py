from pathlib import Path

import pytest
from synth import FakeBackend, Scene
from typer.testing import CliRunner

from sprintkit import __version__
from sprintkit.cli import app
from sprintkit.config import DATA_ROOT_ENV, resolve_data_paths
from sprintkit.context import AnalysisContext
from sprintkit.io.ingest import ingest_inbox, list_clips, output_dir_for
from sprintkit.pipeline import run_analysis
from sprintkit.render.overlay import RenderOptions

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


def test_ingest_moves_dedupes_and_lists(tmp_path):
    paths = resolve_data_paths(tmp_path).ensure()
    Scene(duration=0.3).render(paths.inbox / "a.mp4")
    first = ingest_inbox(paths)
    assert [r.status for r in first] == ["ingested"]
    dest = first[0].destination
    assert dest.exists() and not (paths.inbox / "a.mp4").exists()
    assert (dest.parent / "clip.json").exists()
    # Same file again is recognised as a duplicate and removed from the inbox.
    (paths.inbox / "copy.mp4").write_bytes(dest.read_bytes())
    assert [r.status for r in ingest_inbox(paths)] == ["duplicate"]
    assert list_clips(paths) == [dest]
    assert output_dir_for(dest, paths) == dest.parent / "analysis"

    out = runner.invoke(app, ["list", "--data-root", str(tmp_path)])
    assert "a" in out.output
    probe = runner.invoke(app, ["probe", "a", "--data-root", str(tmp_path)])
    assert probe.exit_code == 0 and '"fps": 120' in probe.output


def test_profile_saved(tmp_path):
    result = runner.invoke(app, ["profile", "--height", "1.83", "--data-root", str(tmp_path)])
    assert result.exit_code == 0
    assert resolve_data_paths(tmp_path).profile.read_text(encoding="utf-8").count("1.83") == 1


def test_ui_renders_analysed_clip(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    paths = resolve_data_paths(tmp_path).ensure()
    clip = paths.inbox / "run.mp4"
    kp = Scene(duration=1.6).render(clip)
    run_analysis(clip, AnalysisContext(), output_dir_for(clip, paths), backend=FakeBackend(kp),
                 render=RenderOptions(realtime=False, slowmo=False))  # fmt: skip
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path))
    ui = Path(__file__).parents[1] / "src" / "sprintkit" / "ui.py"
    at = AppTest.from_file(str(ui), default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("Top speed" in m.label for m in at.metric)


def test_ui_clear_removes_saved_calibration_and_hint(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from sprintkit.context import AthleteHint, TwoPointCalibration

    paths = resolve_data_paths(tmp_path).ensure()
    clip = paths.inbox / "run.mp4"
    Scene(duration=0.5).render(clip)
    ctx = AnalysisContext(
        calibration=TwoPointCalibration(p1=(10, 10), p2=(200, 10), distance_m=4),
        athlete_hint=AthleteHint(frame=0, x=50, y=50),
    )
    out = output_dir_for(clip, paths)
    out.mkdir(parents=True)
    ctx.save(out / "context.json")
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path))
    ui = Path(__file__).parents[1] / "src" / "sprintkit" / "ui.py"
    at = AppTest.from_file(str(ui), default_timeout=120).run()
    assert not at.exception, at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "Athlete marked" in texts and "(10, 10)" in texts
    next(b for b in at.button if b.label.startswith("Clear points")).click().run()
    texts = " ".join(m.value for m in at.markdown)
    assert "No points" in texts and "Athlete marked" not in texts
