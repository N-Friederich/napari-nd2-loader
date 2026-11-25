"""The scale contract that every resampling path has to satisfy.

The failure this guards is a resample factor applied to ``layer.scale`` without
asking which coordinate space the layer is in. Isotropic resampling,
manual reshape and the 2D/3D transition all change shape, so all three have to
answer the same question the same way. These tests state that answer once and
check it on every path, in both toggle states.
"""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

VOXEL = (2.0, 0.5, 0.5)


@pytest.fixture(autouse=True)
def _reset_toggle():
    """Keep the process-global scale toggle from leaking between tests."""
    original = _settings.use_physical_scale()
    yield
    _settings.set_use_physical_scale(original)


def _load(qtbot, monkeypatch, shape, axes, *, physical, isotropic=False, manual=None, voxel=VOXEL):
    """Load ``shape`` eagerly through the widget and return the resulting layer."""
    data = np.zeros(shape, dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, axes, voxel=voxel, channel_names=()))
    _settings.set_use_physical_scale(physical)

    viewer = FakeViewer()
    widget = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget._units_physical_radio.setChecked(physical)
    if manual is not None:
        widget._resample_custom_radio.setChecked(True)
    elif isotropic:
        widget._resample_iso_radio.setChecked(True)
    else:
        widget._resample_off_radio.setChecked(True)
    widget.set_path("sample.nd2")
    widget._memory_eager_radio.setChecked(True)

    if manual is not None:
        widget._keep_ratio_checkbox.setChecked(False)
        for spin, value in zip(
            (widget._target_z_spin, widget._target_y_spin, widget._target_x_spin),
            manual,
            strict=True,
        ):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    widget._load_into_napari()
    return widget, viewer.layers[0]


@pytest.mark.parametrize("physical", [False, True], ids=["toggle-off", "toggle-on"])
@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("no-resampling", {}),
        ("isotropic", {"isotropic": True}),
        ("manual-reshape", {"manual": (8, 32, 32)}),
    ],
)
def test_scale_matches_the_coordinate_space_on_every_resample_path(qtbot, monkeypatch, physical, label, kwargs) -> None:
    """Toggle OFF means unit scale. Toggle ON means voxel size divided by the zoom.

    A resample factor belongs in ``physical_scale`` and never in the scale that is
    applied to the layer, because labels drawn at scale 1 must line up with the
    pixels the layer actually holds -- and after a resample those are the
    resampled pixels.
    """
    _, layer = _load(qtbot, monkeypatch, (4, 64, 64), ("Z", "Y", "X"), physical=physical, **kwargs)

    stored = layer.metadata["physical_scale"]
    assert len(stored) == layer.ndim

    if physical:
        assert tuple(layer.scale) == pytest.approx(tuple(stored))
    else:
        assert tuple(layer.scale) == (1.0,) * layer.ndim

    # physical_scale tracks the resample, at the geometry scipy actually applies.
    # `zoom(grid_mode=False)` holds the outermost sample centres in place, so the
    # spacing scales by (out-1)/(in-1) and not by out/in. Asserting the latter
    # labels a 4 -> 8 upsample at 2 um as 1 um instead of 6/7 um.
    ratio = [v / s for v, s in zip(VOXEL, stored, strict=True)]
    scaled = [(o - 1) / (i - 1) for i, o in zip((4, 64, 64), np.asarray(layer.data).shape, strict=True)]
    assert ratio == pytest.approx(scaled)

    # Said the other way round, which is the property that matters: the physical
    # distance between the outermost sample centres is what it was before. The
    # manual-reshape case is the one the geometry is named after: 4 samples
    # 2 um apart span 6 um between the outermost centres, and resampled to 8 they
    # still span 6 um, so the spacing is 6/7 = 0.857 um. Calling it 2.0/2 = 1.0 um
    # describes a 7 um object that was never imaged.
    for before, after, voxel, spacing in zip((4, 64, 64), np.asarray(layer.data).shape, VOXEL, stored, strict=True):
        assert (after - 1) * spacing == pytest.approx((before - 1) * voxel)


def test_isotropic_lands_on_cubic_voxels_and_keeps_the_extent(qtbot, monkeypatch) -> None:
    """Isotropic aims at 1 + (n-1)*ratio, because it is the gaps that scale.

    A 4-plane stack at 2 um against 1 um pixels becomes 7 planes at 1 um, not 8
    planes at 0.857 um. Both preserve the 6 um extent, but only one is cubic.
    """
    _, layer = _load(
        qtbot, monkeypatch, (4, 4, 4), ("Z", "Y", "X"), physical=True, isotropic=True, voxel=(2.0, 1.0, 1.0)
    )

    assert np.asarray(layer.data).shape == (7, 4, 4)
    assert layer.metadata["physical_scale"] == pytest.approx((1.0, 1.0, 1.0))
    assert (7 - 1) * layer.metadata["physical_scale"][0] == pytest.approx((4 - 1) * 2.0)


def test_an_axis_driven_to_one_sample_is_refused_rather_than_invented(qtbot, monkeypatch) -> None:
    """Going TO a single sample. This one is reachable from a real file.

    The user sets a custom target of 1 on an axis that has more. ``(out-1)/(in-1)``
    is zero there, so no positive spacing describes the result, and the axis keeps
    its own resolution instead.
    """
    widget, layer = _load(
        qtbot, monkeypatch, (4, 8, 6), ("Z", "Y", "X"), physical=True, voxel=(2.0, 0.5, 0.5), manual=(1, 8, 6)
    )

    assert np.asarray(layer.data).shape[0] == 4
    assert layer.metadata["physical_scale"][0] == pytest.approx(2.0)
    assert "Z" in widget._resample_warning_label.text()
    assert "only one slice" in widget._resample_warning_label.text()


def test_an_axis_of_one_sample_is_refused_at_the_helper(qtbot, monkeypatch) -> None:
    """Coming FROM a single sample, which no real ND2 file can present.

    ``nd2.ND2File.sizes`` ends in ``{k: v for k, v in dims.items() if v != 1}``
    and derives ``shape`` back out of it, so a file never hands the widget an
    axis of length one. The guard stays anyway, because the resample helpers take
    any shape and a silently invented voxel size is what it prevents. Pinned at
    the helper rather than through a load, because no load can reach it.
    """
    from napari_nd2_loader._utils import degenerate_axes, centre_to_centre_factors

    assert degenerate_axes((1, 8, 6), [4.0, 1.0, 1.0]) == [0]
    assert centre_to_centre_factors((1, 8, 6), (4, 8, 6))[0] == 1.0
    assert ND2ReaderWidget._without_degenerate_axes([4.0, 1.0, 1.0], (1, 8, 6)) == [1.0, 1.0, 1.0]
