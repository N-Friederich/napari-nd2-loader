"""A load is one act: every layer of a selection, or none of them.

Layers are added one at a time, so a failure at the twelfth of fifteen would
otherwise leave eleven behind, a load group carrying only part of its own file,
and a units control acting on the fragment. The exception then escapes the Qt
slot, which outside napari's notification excepthook aborts the process with
SIGABRT.
"""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file


def _widget_with_fifteen_layers(qtbot, monkeypatch):
    """Five positions by three channels, loaded eagerly."""
    data = np.zeros((5, 3, 8, 6), dtype=np.uint16)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(data, ("P", "C", "Y", "X"), channel_names=("a", "b", "c")),
    )
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("/data/sample.nd2")
    widget._set_all_positions(True)
    widget._set_all_channels(True)
    widget._memory_eager_radio.setChecked(True)
    return widget, viewer


def _fail_on_nth_add(viewer, n):
    """Make ``add_image`` raise on its nth call, counting from one."""
    real = viewer.add_image
    calls = {"n": 0}

    def _adding(*a, **k):
        calls["n"] += 1
        if calls["n"] == n:
            raise RuntimeError("napari refused this layer")
        return real(*a, **k)

    viewer.add_image = _adding
    return calls


def test_a_healthy_load_still_adds_everything(qtbot, monkeypatch) -> None:
    widget, viewer = _widget_with_fifteen_layers(qtbot, monkeypatch)
    widget._load_into_napari()
    assert len(viewer.layers) == 15


@pytest.mark.parametrize(("failing_add", "undone"), [(12, "11 of 15"), (1, "0 of 15")])
def test_a_failure_part_way_leaves_the_viewer_as_it_was(qtbot, monkeypatch, failing_add, undone) -> None:
    """Nothing of the failed load is left behind, and the message says how much went.

    The registry is rolled back too, since the units control resolves a group
    from a load id and a fragment there is worse than nothing; and the message
    names the file, the error and how much was undone, including the first-layer
    case where nothing was.
    """
    widget, viewer = _widget_with_fifteen_layers(qtbot, monkeypatch)
    notes: list[str] = []
    widget._notify = notes.append
    _fail_on_nth_add(viewer, failing_add)

    widget._load_into_napari()

    assert list(viewer.layers) == [], "a failed load must not leave a fragment"
    assert widget._plugin_layers() == []
    assert widget._resolve_load_group().status == "empty"
    assert notes, "the user was told nothing"
    message = notes[-1]
    assert "sample.nd2" in message
    assert "napari refused this layer" in message
    assert undone in message


def test_a_failure_part_way_does_not_escape_the_slot(qtbot, monkeypatch) -> None:
    """Outside napari's excepthook an escaping exception aborts the process, exit 134.

    Aimed at the slot guard itself rather than at a failing add, because a
    failing add is caught one level down by _add_planned_layers and never reaches
    the guard. Deleting the whole try/except from _load_into_napari leaves this
    file, test_failed_browse, test_path_anchoring, test_error_handling and
    test_falsified_gaps all green, 53 tests between them.
    """
    widget, _viewer = _widget_with_fifteen_layers(qtbot, monkeypatch)
    notes: list[str] = []
    widget._notify = notes.append

    def explode() -> None:
        raise RuntimeError("something no inner handler expects")

    monkeypatch.setattr(widget, "_load_selection", explode)

    widget._load_into_napari()  # must not raise

    assert notes, "the guard swallowed it and said nothing"
    assert "sample.nd2" in " ".join(notes), notes


def test_the_slot_lets_the_one_error_a_script_can_act_on_through(qtbot, monkeypatch) -> None:
    """LazyUnavailableError is raised where there is no dialog to ask on.

    Catching it here would leave a scripted caller with no way to hear about it,
    which is the reason the guard names it.
    """
    from napari_nd2_loader import LazyUnavailableError

    widget, _viewer = _widget_with_fifteen_layers(qtbot, monkeypatch)
    widget._notify = lambda _m: None

    def refuse() -> None:
        raise LazyUnavailableError("no lazy path")

    monkeypatch.setattr(widget, "_load_selection", refuse)

    with pytest.raises(LazyUnavailableError):
        widget._load_into_napari()


def test_layers_already_in_the_viewer_survive_a_rollback(qtbot, monkeypatch) -> None:
    """Rollback removes what this load added, and nothing else."""
    widget, viewer = _widget_with_fifteen_layers(qtbot, monkeypatch)
    widget._notify = lambda _m: None
    foreign = viewer.add_image(np.zeros((4, 4), np.uint16), name="someone_elses")
    _fail_on_nth_add(viewer, 12)

    widget._load_into_napari()

    assert list(viewer.layers) == [foreign]


def test_a_decode_failure_during_preparation_adds_nothing(qtbot, monkeypatch) -> None:
    """Preparation happens before any layer is added, so a failure there is free."""
    data = np.zeros((3, 8, 6), dtype=np.uint16)
    cls = make_nd2_class(data, ("C", "Y", "X"), channel_names=("a", "b", "c"))

    class _BadCompute(cls):
        def to_dask(self, wrapper: bool = True, copy: bool = True):
            import dask.array as da_

            def _boom(_block):
                raise RuntimeError("decode failed")

            arr = da_.from_array(self._served, chunks=self._served.shape)
            # dtype= on purpose: without it dask calls the function on a meta
            # array to infer the type, and this one never returns.
            return arr.map_blocks(_boom, dtype=self._served.dtype)

    patch_nd2_file(monkeypatch, widget_module, _BadCompute)
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("/data/sample.nd2")
    widget._set_all_channels(True)
    widget._memory_eager_radio.setChecked(True)
    notes: list[str] = []
    widget._notify = notes.append

    widget._load_into_napari()  # must not raise

    assert list(viewer.layers) == []
    assert notes
