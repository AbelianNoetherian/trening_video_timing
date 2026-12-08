import numpy as np
import pytest
from synth import write_video

from sprintkit.io.probe import probe_video


def _frames(n, w=64, h=48):
    return [np.full((h, w, 3), (i * 7) % 255, np.uint8) for i in range(n)]


def test_high_fps_original_uses_timestamps(tmp_path):
    path = tmp_path / "orig.mp4"
    write_video(path, _frames(48), fps=240, capture_fps_tag=240)
    info = probe_video(path)
    assert info.timebase_source == "pts"
    assert info.fps == pytest.approx(240, rel=1e-3)
    assert info.n_frames == 48
    assert info.timestamps[-1] == pytest.approx(47 / 240, abs=1e-4)


def test_baked_slow_motion_uses_capture_tag(tmp_path):
    path = tmp_path / "slowmo.mp4"
    write_video(path, _frames(48), fps=240, pts_fps=30, capture_fps_tag=240)
    info = probe_video(path)
    assert info.container_fps == pytest.approx(30, rel=1e-3)
    assert info.timebase_source == "capture_tag_slowmo"
    assert info.fps == 240
    assert info.slowmo_factor == pytest.approx(8)
    assert info.timestamps[-1] == pytest.approx(47 / 240)
    assert any("Slow-motion playback is baked" in w for w in info.warnings)


def test_user_override_and_low_fps_warning(tmp_path):
    path = tmp_path / "plain.mp4"
    write_video(path, _frames(30), fps=30)
    info = probe_video(path)
    assert info.fps == pytest.approx(30, rel=1e-3)
    assert any("ground contact times cannot be measured" in w for w in info.warnings)

    forced = probe_video(path, fps_override=120)
    assert forced.timebase_source == "user"
    assert forced.timestamps[1] == pytest.approx(1 / 120)
    assert any("user-supplied" in w for w in forced.warnings)
