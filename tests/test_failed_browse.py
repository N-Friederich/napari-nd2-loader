"""A browse that fails must not leave the previous file loadable.

``_read_metadata`` assigns its state only once every read has succeeded. Without
that, a file that fails partway leaves the previous file's path, sizes, axes,
voxel size, names and ticked boxes in place, and pressing Load loads the previous
file under the previous file's name with nothing on screen saying so.
"""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader._core import absolute_path
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

# Spelled the POSIX way and compared through absolute_path, which is what
# set_path stores. On Windows abspath puts the working drive in front, so
# "/data/first.nd2" comes back as "D:\data\first.nd2" there, and a comparison
# against the literal failed on the Windows cell alone.
GOOD = "/data/first.nd2"
BROKEN = "/data/broken.nd2"


def _path_aware_nd2(monkeypatch):
    """One good file and one unreadable file, told apart by path.

    Patching the whole class to raise would make the *previous* file unreadable
    too. The question here is a Load that succeeds on the old file after browsing
    to a new one, not one that fails on it.
    """
    data = np.arange(4 * 8 * 6, dtype=np.uint16).reshape((4, 8, 6))
    good = make_nd2_class(data, ("Z", "Y", "X"), channel_names=("GFP",))

    class _ByPath(good):
        def __init__(self, path):
            if absolute_path(path) == absolute_path(BROKEN):
                raise OSError("file not recognized as ND2")
            super().__init__(path)

    patch_nd2_file(monkeypatch, widget_module, _ByPath)


@pytest.fixture
def loaded(qtbot, monkeypatch):
    """A widget with a good file already read, beside a file that cannot be read."""
    _path_aware_nd2(monkeypatch)
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path(GOOD)
    assert widget._sizes == {"Z": 4, "Y": 8, "X": 6}
    widget._memory_eager_radio.setChecked(True)
    return widget, viewer


def test_a_failed_browse_forgets_the_previous_file(loaded, monkeypatch) -> None:
    """The whole reset: state, labels, tick lists, `_lazy_failure`, and a notice naming the file.

    `_lazy_failure` is a fact about one file, so the clear has to include it.
    """
    widget, _ = loaded
    notes: list[str] = []
    widget._notify = notes.append
    widget._lazy_failure = "this file cannot be memory-mapped"
    widget.set_path(BROKEN)

    assert widget._path == ""
    assert widget._sizes == {}
    assert widget._axes == []
    assert widget._voxel_um == {"Z": None, "Y": None, "X": None}
    assert widget._channel_names == []
    assert widget._position_names == []
    assert widget._dask_chunk is None
    assert widget._lazy_failure == ""
    assert widget._axes_label.text() == "-"
    assert widget._voxel_label.text() == "-"
    # The tick lists fall back to the no-file default; what must be gone is any
    # trace of the previous file's own names.
    labels = [cb.text() for cb in widget._channel_checkboxes]
    assert "GFP" not in labels, labels
    assert notes, "the user was told nothing"
    assert "broken.nd2" in notes[0]


def test_load_after_a_failed_browse_loads_nothing(loaded, monkeypatch) -> None:
    """Nothing is added, though the previous file is still perfectly readable.

    That readability is what makes stale state dangerous. Only the browse failed.
    """
    widget, viewer = loaded
    notes: list[str] = []
    widget._notify = notes.append
    widget.set_path(BROKEN)
    widget._load_into_napari()

    assert viewer.layers == [], "the previous file was loaded under the failed file's browse"


def test_cancelling_the_dialog_keeps_the_loaded_file(loaded, monkeypatch) -> None:
    """Cancel is not a failed read, and must not clear anything.

    ``_browse_file`` returns before ``set_path`` when the dialog is cancelled,
    and ``set_path("")`` is a no-op, so both routes leave the widget alone.
    """
    widget, _ = loaded
    monkeypatch.setattr(widget_module.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))

    widget._browse_file()
    widget.set_path("")

    assert widget._path == absolute_path(GOOD)
    assert widget._sizes == {"Z": 4, "Y": 8, "X": 6}
