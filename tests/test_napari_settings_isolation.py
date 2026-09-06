"""Nothing in this suite may write to the user's own napari settings.

Setting ``experimental.async_`` on the live settings object makes napari save it
straight into the user's real configuration file. ``isolated_napari_config`` is
the supported way to avoid that, and this pins that a write made under it lands
in the throwaway file.
"""

from __future__ import annotations

import sys
import subprocess

from ._fakes import isolated_napari_config


def test_a_setting_written_under_it_lands_in_the_throwaway_file(tmp_path) -> None:
    """The config path is the throwaway under tmp_path, not the user's own file."""
    env = isolated_napari_config(tmp_path)
    code = (
        "from napari.settings import get_settings;s = get_settings();s.experimental.async_ = True;print(s.config_path)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=180)

    assert out.returncode == 0, out.stderr[-500:]
    assert str(tmp_path) in out.stdout, out.stdout
    assert (tmp_path / "settings.yaml").exists()
    assert "async_" in (tmp_path / "settings.yaml").read_text()
