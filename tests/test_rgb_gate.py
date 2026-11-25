"""A sample axis napari cannot colour must not cost the whole load.

Real napari raises ValueError when ``rgb=True`` meets a trailing axis that is not
3 or 4, so setting ``rgb`` from the bare presence of nd2's ``S`` axis fails the
whole load on a file whose sample axis is any other length.

The gate is a conjunction of three things, and each is needed. nd2's own
``is_rgb`` is true for 3 or 4 components per channel but only puts ``S`` in
``sizes`` at 3, folding four components into ``C`` instead, so ``is_rgb`` alone
would claim an axis that is not there. ``S`` last is what ``rgb=True`` means to
napari. And the length is what napari validates.

This closes a crash. It does not add RGB support and nothing about RGB is
advertised anywhere as a result.
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file


def _load(qtbot, monkeypatch, shape, axes, *, viewer=None):
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(np.zeros(shape, np.uint8), axes, channel_names=()))
    viewer = viewer if viewer is not None else FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    notes: list[str] = []
    widget._notify = notes.append
    widget.set_path("/data/x.nd2")
    widget._resample_off_radio.setChecked(True)
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()
    return widget, viewer, notes


@pytest.mark.parametrize("length", [3, 4])
def test_a_colour_sample_axis_still_loads_as_colour(qtbot, monkeypatch, length) -> None:
    _, viewer, _ = _load(qtbot, monkeypatch, (8, 6, length), ("Y", "X", "S"), viewer=ViewerModel())
    layer = viewer.layers[0]
    assert layer.rgb is True
    assert layer.ndim == 2
    assert np.asarray(layer.data).shape == (8, 6, length)


@pytest.mark.parametrize("length", [2, 5])
def test_a_sample_axis_napari_cannot_colour_still_loads(qtbot, monkeypatch, length) -> None:
    """The load survives, and the user is told why it is not colour.

    The per-axis scale metadata covers S like any other non-spatial axis.
    """
    _, viewer, notes = _load(qtbot, monkeypatch, (8, 6, length), ("Y", "X", "S"), viewer=ViewerModel())

    assert len(viewer.layers) == 1, "the load must not be lost"
    layer = viewer.layers[0]
    assert layer.rgb is False
    assert layer.ndim == 3, "S becomes an ordinary axis with its own slider"
    assert tuple(str(a) for a in layer.axis_labels) == ("Y", "X", "S")
    assert any("colour" in n for n in notes), notes
    assert len(layer.metadata["physical_scale"]) == 3
    # S has no physical size, so it records None like any other non-spatial axis.
    assert layer.metadata["physical_scale"][-1] is None


def test_a_file_nd2_does_not_call_rgb_is_not_treated_as_rgb(qtbot, monkeypatch) -> None:
    """The `is_rgb` half of the conjunction."""
    cls = make_nd2_class(np.zeros((8, 6, 3), np.uint8), ("Y", "X", "S"), channel_names=())

    class _NotRgb(cls):
        is_rgb = False

    patch_nd2_file(monkeypatch, widget_module, _NotRgb)
    viewer = ViewerModel()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget._notify = lambda _m: None
    widget.set_path("/data/x.nd2")
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()

    assert viewer.layers[0].rgb is False
    assert viewer.layers[0].ndim == 3


def test_a_greyscale_file_is_untouched(qtbot, monkeypatch) -> None:
    _, viewer, _ = _load(qtbot, monkeypatch, (4, 8, 6), ("Z", "Y", "X"), viewer=ViewerModel())
    assert viewer.layers[0].rgb is False
    assert viewer.layers[0].ndim == 3


def test_the_gate_reports_the_three_conditions_independently(qtbot, monkeypatch) -> None:
    """Each condition alone is not enough, which is the reason for the conjunction."""
    widget, _, _ = _load(qtbot, monkeypatch, (8, 6, 3), ("Y", "X", "S"))
    assert widget._rgb_ready() is True

    widget._file_is_rgb = False
    assert widget._rgb_ready() is False, "nd2's own verdict"

    widget._file_is_rgb = True
    widget._sizes = {"Y": 8, "X": 6, "S": 2}
    assert widget._rgb_ready() is False, "the trailing length"

    widget._sizes = {"Y": 8, "S": 3, "X": 6}
    widget._axes = ["Y", "S", "X"]
    assert widget._rgb_ready() is False, "S must be the trailing axis"
