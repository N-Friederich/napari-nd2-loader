"""RGB files load as one colour image with the sample axis folded away."""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file


@pytest.fixture(autouse=True)
def _reset_toggle():
    original = _settings.use_physical_scale()
    yield
    _settings.set_use_physical_scale(original)


def _load(qtbot, monkeypatch, data, axes, *, voxel=(2.0, 0.5, 0.5), isotropic=False):
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, axes, voxel=voxel, channel_names=()))
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("sample.nd2")
    if isotropic:
        widget._resample_iso_radio.setChecked(True)
    else:
        widget._resample_off_radio.setChecked(True)
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()
    return widget, viewer


def test_rgb_loads_as_a_colour_image_not_a_three_slice_stack(qtbot, monkeypatch) -> None:
    """nd2 reports RGB samples on the ``S`` axis, which napari needs told about.

    Without ``rgb=True`` napari sees a third spatial dimension and shows three
    greyscale slices on a slider instead of one colour image.
    """
    data = np.zeros((8, 6, 3), dtype=np.uint8)
    _, viewer = _load(qtbot, monkeypatch, data, ("Y", "X", "S"))

    layer = viewer.layers[0]
    assert layer.rgb is True
    assert np.asarray(layer.data).shape == (8, 6, 3)
    # S is a sample index, not an axis the user scrolls or scales.
    assert layer.axis_labels == ("Y", "X")
    assert len(layer.scale) == 2


def test_rgb_with_a_z_axis_keeps_the_spatial_labels(qtbot, monkeypatch) -> None:
    """A ZYX RGB volume keeps three spatial labels and a three-entry scale."""
    data = np.zeros((4, 8, 6, 3), dtype=np.uint8)
    _, viewer = _load(qtbot, monkeypatch, data, ("Z", "Y", "X", "S"))

    layer = viewer.layers[0]
    assert layer.rgb is True
    assert layer.axis_labels == ("Z", "Y", "X")
    assert len(layer.scale) == 3
    assert layer.metadata["physical_scale"] == (2.0, 0.5, 0.5)


def test_rgb_resamples_without_touching_the_sample_axis(qtbot, monkeypatch) -> None:
    """Isotropic resampling must not interpolate across colour channels."""
    data = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    _, viewer = _load(qtbot, monkeypatch, data, ("Z", "Y", "X", "S"), voxel=(0.4, 0.1, 0.1), isotropic=True)

    layer = viewer.layers[0]
    # Z upsampled to make voxels cubic: endpoint aligned, so 1 + 3*4 = 13 planes.
    # The sample axis is untouched.
    assert np.asarray(layer.data).shape == (13, 8, 8, 3)
    assert layer.rgb is True
