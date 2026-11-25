"""The widget's own path must survive the working directory changing.

nd2's lazy arrays hold an absolute path and go on resolving after an os.chdir,
verified on a real file. The widget stores ``_path`` as an abspath for the same
reason: held exactly as given, a relative name stops resolving and the second
Load fails on a file the first Load read.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    previous = Path.cwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(previous)


def _widget(qtbot, monkeypatch, seen=None):
    data = np.zeros((4, 8, 6), dtype=np.uint16)
    cls = make_nd2_class(data, ("Z", "Y", "X"), channel_names=())

    class _Recording(cls):
        def __init__(self, path):
            if seen is not None:
                seen.append(path)
            if not Path(path).exists():
                raise FileNotFoundError(path)
            super().__init__(path)

    patch_nd2_file(monkeypatch, widget_module, _Recording)
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    return widget, viewer


def test_a_second_load_still_works_after_a_chdir(qtbot, monkeypatch, in_tmp, tmp_path_factory) -> None:
    """The second Load finds the file from a different working directory.

    Also pins what ``_path`` holds: the abspath of what was given, so a relative
    name is anchored at the cwd of the moment and an absolute one is kept as it
    is, neither of them resolved.
    """
    (in_tmp / "sample.nd2").write_bytes(b"")
    seen: list[str] = []
    widget, viewer = _widget(qtbot, monkeypatch, seen)
    widget._notify = lambda _m: None
    widget.set_path("sample.nd2")
    assert Path(widget._path) == in_tmp / "sample.nd2", "a relative path is stored absolute"
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()
    assert len(viewer.layers) == 1

    elsewhere = tmp_path_factory.mktemp("elsewhere")
    os.chdir(elsewhere)
    widget._load_into_napari()

    assert len(viewer.layers) == 2, "the second Load could not find the file"
    assert all(Path(p).is_absolute() for p in seen), seen

    widget.set_path(str(in_tmp / "sample.nd2"))
    assert Path(widget._path) == in_tmp / "sample.nd2", "an absolute path is kept as given"


def test_a_user_path_is_expanded(qtbot, monkeypatch, tmp_path) -> None:
    """`~` is a path a user types, and nd2 would not expand it.

    The file is really there and really read, and the assertion is what the path
    became rather than what it does not contain. Pointed at a file that does not
    exist, the read fails, `_forget_file` sets `_path` back to "", and
    `"~" not in ""` holds for every input including one with expanduser deleted
    from `absolute_path` outright.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / "sample.nd2").write_bytes(b"")
    monkeypatch.setenv("HOME", str(home))
    # ntpath.expanduser reads USERPROFILE and has ignored HOME since Python 3.8,
    # so without this the Windows cell expanded "~" to the runner's real profile.
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    widget, _ = _widget(qtbot, monkeypatch)
    widget._notify = lambda _m: None

    widget.set_path("~/sample.nd2")

    assert Path(widget._path) == home / "sample.nd2"
    assert widget._sizes, "the file was actually read, so the path really resolved"


def test_a_symlink_is_stored_as_the_link_and_not_as_its_target(qtbot, monkeypatch, tmp_path) -> None:
    """A user who opened a link meant the link.

    `absolute_path` is deliberately abspath and not resolve. Making it resolve
    leaves every other test in this file green, so the claim is pinned here.
    """
    real = tmp_path / "real.nd2"
    real.write_bytes(b"")
    link = tmp_path / "link.nd2"
    try:
        link.symlink_to(real)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable in this environment: {exc}")
    widget, _ = _widget(qtbot, monkeypatch)
    widget._notify = lambda _m: None

    widget.set_path(str(link))

    assert Path(widget._path) == link, "the link the user opened, not what it points at"
    assert Path(widget._path).name == "link.nd2"
