"""Microns belong to the axes measured in microns.

Labelling every axis of a layer tells a time axis it is measured in micrometres
and records 1.0 for it in ``physical_scale``. That contradicts the per-axis
contract for uncalibrated spatial axes, where unknown is None and never a
plausible number. napari puts the unit on the dimension sliders and in the status
bar, so it is user-visible.

Deriving a real interval from nd2's per-frame timestamps is a separate feature
and is not this.
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

VOXEL = (2.0, 0.5, 0.5)


@pytest.fixture(autouse=True)
def _reset_toggle():
    original = _settings.use_physical_scale()
    yield
    _settings.set_use_physical_scale(original)


def _load(
    qtbot,
    monkeypatch,
    *,
    physical,
    viewer=None,
    shape=(3, 4, 8, 6),
    axes=("T", "Z", "Y", "X"),
    notes: list[str] | None = None,
):
    patch_nd2_file(
        monkeypatch, widget_module, make_nd2_class(np.zeros(shape, np.uint16), axes, voxel=VOXEL, channel_names=())
    )
    _settings.set_use_physical_scale(physical)
    viewer = viewer if viewer is not None else FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget._units_physical_radio.setChecked(physical)
    widget.set_path("sample.nd2")
    widget._resample_off_radio.setChecked(True)
    widget._memory_eager_radio.setChecked(True)
    if notes is not None:
        widget._notify = notes.append
    widget._load_into_napari()
    return widget, viewer


def test_the_time_axis_records_none_not_one(qtbot, monkeypatch) -> None:
    """None in the contract, 1.0 in the display value, which cannot hold None.

    A T axis is not a missing measurement either, so the partial-calibration
    note must not fire and snap the whole load to pixels.
    """
    notes: list[str] = []
    _, viewer = _load(qtbot, monkeypatch, physical=True, notes=notes)
    layer = viewer.layers[0]

    stored = layer.metadata["physical_scale"]
    assert stored == (None, 2.0, 0.5, 0.5), stored
    assert tuple(layer.scale) == (1.0, 2.0, 0.5, 0.5)
    assert not any("calibration" in n.lower() for n in notes), notes


@pytest.mark.parametrize(("physical", "spatial_unit"), [(True, "micrometer"), (False, "pixel")])
def test_a_real_napari_layer_is_not_told_the_time_axis_is_microns(qtbot, monkeypatch, physical, spatial_unit) -> None:
    """Pinned on a real layer. FakeLayer.units is a bare attribute and proves nothing."""
    widget, viewer = _load(qtbot, monkeypatch, physical=physical, viewer=ViewerModel())
    layer = viewer.layers[0]
    widget._sync_layer_units([layer], physical)

    units = tuple(str(u) for u in layer.units)
    assert units[0] == "pixel", units
    assert set(units[1:]) == {spatial_unit}, units


def test_a_timelapse_can_still_be_flipped_to_microns(qtbot, monkeypatch) -> None:
    """A None anywhere in `physical_scale` must not block the flip.

    T records None, so a rule that skips any layer holding one refuses every
    timelapse. The rule asks whether a *spatial* axis is missing.
    """
    widget, viewer = _load(qtbot, monkeypatch, physical=False)
    layer = viewer.layers[0]
    viewer.layers.selection.select_only(layer)
    notes: list[str] = []
    widget._notify = notes.append

    widget._units_physical_radio.setChecked(True)
    widget._update_into_napari()

    assert tuple(layer.scale) == (1.0, 2.0, 0.5, 0.5)
    assert not any("calibration" in n.lower() for n in notes), notes


def test_a_genuinely_uncalibrated_spatial_axis_still_refuses(qtbot, monkeypatch) -> None:
    """The distinction that makes the rule above safe."""
    widget, viewer = _load(qtbot, monkeypatch, physical=False)
    layer = viewer.layers[0]
    metadata = dict(layer.metadata)
    metadata["physical_scale"] = (None, None, 0.5, 0.5)  # T unitless, Z uncalibrated
    layer.metadata = metadata
    viewer.layers.selection.select_only(layer)
    notes: list[str] = []
    widget._notify = notes.append

    widget._units_physical_radio.setChecked(True)
    widget._update_into_napari()

    assert tuple(layer.scale) == (1.0, 1.0, 1.0, 1.0), "an unmeasured Z must still block the flip"
    assert any("calibration" in n.lower() for n in notes), notes
    missing_axes = notes[-1].split("(")[-1].split(")")[0]
    assert "Z" in missing_axes and "T" not in missing_axes
