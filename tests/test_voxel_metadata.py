"""Voxel calibration that the file does not contain must stay absent.

``metadata['physical_scale']`` is a data contract, not a display value: it is
where the truth about the file survives the scale toggle stripping physical units
out of ``layer.scale``. Writing an invented 1.0 into it would lie in the one place
built to preserve the truth, and the lie travels -- a script reading
``physical_scale`` gets a plausible number with nothing beside it to say the file
never measured that axis.
"""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._widget import _safe_voxel_sizes_um

from ._fakes import FakeLayer, FakeViewer, make_nd2_class, patch_nd2_file


class _Voxel:
    def __init__(self, z, y, x) -> None:
        self.z, self.y, self.x = z, y, x


class _File:
    """``voxel`` is what ``voxel_size()`` returns, or the exception it raises."""

    def __init__(self, voxel) -> None:
        self._voxel = voxel

    def voxel_size(self):
        if isinstance(self._voxel, Exception):
            raise self._voxel
        return self._voxel


@pytest.fixture(autouse=True)
def _reset_toggle():
    original = _settings.use_physical_scale()
    yield
    _settings.set_use_physical_scale(original)


@pytest.mark.parametrize(
    ("label", "voxel", "expected"),
    [
        ("all known", _Voxel(2.0, 0.1, 0.1), {"Z": 2.0, "Y": 0.1, "X": 0.1}),
        ("z missing", _Voxel(None, 0.1, 0.1), {"Z": None, "Y": 0.1, "X": 0.1}),
        ("z zero", _Voxel(0.0, 0.1, 0.1), {"Z": None, "Y": 0.1, "X": 0.1}),
        ("z negative", _Voxel(-1.0, 0.1, 0.1), {"Z": None, "Y": 0.1, "X": 0.1}),
        ("all missing", _Voxel(None, None, None), {"Z": None, "Y": None, "X": None}),
        ("all zero", _Voxel(0.0, 0.0, 0.0), {"Z": None, "Y": None, "X": None}),
        ("call raises", OSError("truncated"), {"Z": None, "Y": None, "X": None}),
    ],
)
def test_unknown_voxel_sizes_stay_unknown_per_axis(label, voxel, expected) -> None:
    """Unknown is per-axis: a missing Z must not discard a known XY calibration.

    Zero and negative sizes fold into the same sentinel. Neither is a measurement:
    a zero step divides by zero when used as a ratio, and a negative one flips the
    axis. Treating them as unknown is the same defect with the same fix. A
    ``voxel_size()`` that raises knows nothing at all, rather than knowing 1.0.
    """
    assert _safe_voxel_sizes_um(_File(voxel)) == expected


def _load(qtbot, monkeypatch, *, voxel, isotropic, physical=False, notes=None):
    data = np.zeros((4, 64, 64), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("Z", "Y", "X"), voxel=voxel, channel_names=()))
    _settings.set_use_physical_scale(physical)

    viewer = FakeViewer()
    widget = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    if notes is not None:
        monkeypatch.setattr(widget, "_notify", notes.append)
    widget.set_path("sample.nd2")
    if isotropic:
        widget._resample_iso_radio.setChecked(True)
    else:
        widget._resample_off_radio.setChecked(True)
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()
    return widget, viewer.layers[0]


def test_isotropic_is_off_by_default(qtbot, monkeypatch) -> None:
    """Interpolating slices that were never acquired is a deliberate act.

    napari renders anisotropic volumes correctly when given a scale, so isotropic
    resampling buys nothing for viewing. It exists for downstream tools that
    require cubic voxels.
    """
    data = np.zeros((4, 8, 8), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("Z", "Y", "X"), channel_names=()))
    widget = widget_module.ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)

    assert widget._resample_iso_radio.isChecked() is False


def test_no_zoom_is_invented_from_an_uncalibrated_axis(qtbot, monkeypatch) -> None:
    """A missing Z with fine XY must not produce a 10x Z upsample out of nothing."""
    notes: list[str] = []
    _, layer = _load(qtbot, monkeypatch, voxel=(None, 0.1, 0.1), isotropic=True, notes=notes)

    assert np.asarray(layer.data).shape == (4, 64, 64)  # untouched
    assert any("calibrat" in note.lower() for note in notes), notes


def test_a_partly_calibrated_file_loads_in_pixels_rather_than_a_mixed_scale(qtbot, monkeypatch) -> None:
    """A scale of (1.0, 0.1, 0.1) is not a partial geometry but a wrong one.

    Z at one pixel per plane while XY are microns is invisible in 2D and wrong the
    moment the view is 3D, so the load refuses microns for the whole group rather
    than applying them to the axes that happen to be calibrated. The metadata
    still carries the None, so nothing is lost and nothing is guessed.
    """
    notes: list[str] = []
    widget, layer = _load(qtbot, monkeypatch, voxel=(None, 0.1, 0.1), isotropic=False, physical=True, notes=notes)

    assert tuple(layer.scale) == (1.0, 1.0, 1.0)
    assert layer.metadata["physical_scale"] == (None, 0.1, 0.1)
    assert layer.metadata["napari_nd2_loader"]["coordinate_mode"] == "pixel"
    assert any("calibrat" in note.lower() for note in notes), notes
    # The control must not go on showing a mode that was not applied.
    assert widget._units_pixels_radio.isChecked() is True
    assert widget._units_physical_radio.isChecked() is False


def test_physical_update_refuses_partly_calibrated_layers_and_says_why(qtbot, monkeypatch) -> None:
    """An uncalibrated spatial axis is blocked before Update and names why."""
    notes: list[str] = []
    widget, layer = _load(qtbot, monkeypatch, voxel=(None, 0.1, 0.1), isotropic=False, notes=notes)

    notes.clear()
    widget._units_physical_radio.setChecked(True)
    assert widget._current_plan().blocked
    assert "uncalibrated" in widget._current_plan().blocked.lower()
    widget._update_into_napari()

    assert tuple(layer.scale) == (1.0, 1.0, 1.0)  # unchanged: cannot set a complete scale
    assert notes and "uncalibrated" in notes[0].lower(), notes


def test_pixel_update_leaves_foreign_layers_alone(qtbot, monkeypatch) -> None:
    """Rescaling through Update acts on layers this plugin loaded, never on foreign layers."""
    notes: list[str] = []
    widget, nd2_layer = _load(qtbot, monkeypatch, voxel=(2.0, 0.5, 0.5), isotropic=False, physical=True, notes=notes)

    viewer = widget.viewer
    foreign = FakeLayer(np.zeros((4, 8, 6)), name="someone_elses", scale=(3.0, 0.25, 0.25))
    viewer.layers.append(foreign)
    viewer.layers.selection.append(nd2_layer)
    viewer.layers.selection.append(foreign)

    notes.clear()
    widget._units_pixels_radio.setChecked(True)
    widget._update_into_napari()

    assert tuple(foreign.scale) == (3.0, 0.25, 0.25)  # untouched
    assert tuple(nd2_layer.scale) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    ("axes_calibrated", "voxel", "expected", "flagged"),
    [
        ((False, False, False), (1.0, 1.0, 1.0), {"Z": None, "Y": None, "X": None}, True),
        ((True, True, False), (1.0, 0.25, 0.25), {"Z": None, "Y": 0.25, "X": 0.25}, True),
        (None, (2.0, 0.5, 0.5), {"Z": 2.0, "Y": 0.5, "X": 0.5}, False),
    ],
    ids=["all uncalibrated", "z uncalibrated", "no flag"],
)
def test_an_axis_the_file_marks_uncalibrated_is_recorded_as_none(
    qtbot, monkeypatch, axes_calibrated, voxel, expected, flagged
) -> None:
    """nd2 reports 1.0 for an uncalibrated axis. Only axesCalibrated tells them apart.

    Measured against rois.nd2 in nd2's own sample set, which reports
    axesCalibrated=(False, False, False) alongside a voxel size of 1.0, 1.0, 1.0.
    Taken at face value that records a one-micron step the file never had, and
    1.0 is a perfectly ordinary real step size, so nothing downstream can tell.

    The flag is read per axis, so the common widefield case (a real XY pixel size,
    no Z step) keeps the XY calibration the file does have. A missing flag means
    "no information", not "uncalibrated", and the values are trusted as before.
    """
    data = np.zeros((4, 8, 8), dtype=np.uint16)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(data, ("Z", "Y", "X"), voxel=voxel, axes_calibrated=axes_calibrated),
    )

    widget = widget_module.ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    widget.set_path("/data/sample.nd2")

    assert widget._voxel_um == expected
    voxel_text = widget._voxel_label.text()
    assert ("uncalibrated" in voxel_text or "not recorded" in voxel_text) is flagged


def test_physical_units_say_the_load_stays_in_pixels(qtbot, monkeypatch) -> None:
    """Choosing physical units on a partly-calibrated file says what the load will do.

    The load refuses a micrometre scale on some axes only and snaps to pixels,
    so the line must say that, not promise micrometres with one axis at 1.
    """
    data = np.zeros((4, 8, 8), dtype=np.uint16)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(data, ("Z", "Y", "X"), voxel=(1.0, 0.25, 0.25), axes_calibrated=(True, True, False)),
    )

    widget = widget_module.ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    widget.set_path("/data/widefield.nd2")
    widget._units_physical_radio.setChecked(True)

    text = widget._units_label.text()
    assert "Z" in text
    assert "uncalibrated" in text
    assert "loads in pixels" in text
    assert "µm" not in text.split("pixels")[0]


class TestTheCoordinateModeIsRecordedNotInferred:
    """A file calibrated at exactly 1.0 um per voxel is not pixels.

    Its micron scale is (1.0, 1.0, 1.0), which is byte-identical to the pixel
    scale, so no arithmetic on ``layer.scale`` can tell the two apart. The mode
    is therefore written on the layer when it is applied and read back from
    there, and these pin both halves: that the boundary value is classified
    correctly, and that recording it does not blind the panel to a scale someone
    changed afterwards.
    """

    def _one_micron(self, qtbot, monkeypatch, *, physical: bool):
        return _load(
            qtbot,
            monkeypatch,
            voxel=(1.0, 1.0, 1.0),
            isotropic=False,
            physical=physical,
            notes=[],
        )

    @pytest.mark.parametrize(("physical", "mode"), [(True, "physical"), (False, "pixel")])
    def test_a_one_micron_file_loaded_in_microns_is_recorded_as_microns(
        self, qtbot, monkeypatch, physical, mode
    ) -> None:
        """Same numbers either way. Only the record separates them, and the panel reads it.

        The lit segment is the visible half: the panel must not light px for a
        µm file.
        """
        widget, layer = self._one_micron(qtbot, monkeypatch, physical=physical)

        assert tuple(layer.scale) == (1.0, 1.0, 1.0)
        assert layer.metadata["physical_scale"] == (1.0, 1.0, 1.0)
        assert layer.metadata["napari_nd2_loader"]["coordinate_mode"] == mode

        widget.viewer.layers.selection.select_only(layer)
        widget._update_layer_state_label()
        assert ("µm" in widget._layer_state_label.text()) is physical
        assert ("px" in widget._layer_state_label.text()) is (not physical)

    def test_update_rewrites_the_record(self, qtbot, monkeypatch) -> None:
        """Or the stored mode goes stale after a coordinate switch."""
        widget, layer = self._one_micron(qtbot, monkeypatch, physical=False)
        widget.viewer.layers.selection.select_only(layer)

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()
        assert layer.metadata["napari_nd2_loader"]["coordinate_mode"] == "physical"

        widget._units_pixels_radio.setChecked(True)
        widget._update_into_napari()
        assert layer.metadata["napari_nd2_loader"]["coordinate_mode"] == "pixel"
