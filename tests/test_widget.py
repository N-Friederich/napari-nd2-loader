"""Widget load-path tests: blank hiding, drop-then-load, the volume-texture note.

These drive ND2ReaderWidget against a fake viewer and a synthetic nd2 file so
the real (segfault-prone) napari GL canvas is never constructed. The scale
toggle and the channel/position split are covered layout by layout in
test_axis_matrix.py.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

_widget = pytest.importorskip("napari_nd2_loader._widget")

from napari_nd2_loader import _settings  # noqa: E402
from napari_nd2_loader._utils import max_3d_texture_size  # noqa: E402
from napari_nd2_loader._widget import ND2ReaderWidget  # noqa: E402

from ._fakes import FakeViewer, make_nd2_class  # noqa: E402


def _stub_texture_sizes(monkeypatch, currsize, value):
    """Replace napari's get_max_texture_sizes with a stub of known cache state."""
    napari_gl = pytest.importorskip("napari._vispy.utils.gl")

    def fake():
        return (value, value // 2)

    fake.cache_info = lambda: types.SimpleNamespace(hits=0, misses=0, maxsize=None, currsize=currsize)
    monkeypatch.setattr(napari_gl, "get_max_texture_sizes", fake)


@pytest.fixture(autouse=True)
def _reset_scale_setting():
    """Keep the shared scale setting from leaking between tests."""
    original = _settings.use_physical_scale()
    yield
    _settings.set_use_physical_scale(original)


def _install_nd2(monkeypatch, data, axes, voxel=(2.0, 0.5, 0.5), channel_names=("GFP", "blank")):
    monkeypatch.setattr(_widget.nd2, "ND2File", make_nd2_class(data, axes, voxel, channel_names))


def _load(qtbot, monkeypatch, *, use_physical, hide_blank=False, data=None, axes=("C", "Z", "Y", "X"), notes=None):
    if data is None:
        data = np.zeros((2, 4, 8, 8), dtype=np.uint16)
        data[0] = 100  # GFP channel non-blank
    _install_nd2(monkeypatch, data, axes)
    _settings.set_use_physical_scale(use_physical)

    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    if notes is not None:
        monkeypatch.setattr(widget, "_notify", notes.append)
    widget.set_path("/data/sample.nd2")
    # The panel's default is the first position only.
    widget._set_all_positions(True)
    # Deterministic eager load with no resampling so scale == voxel size.
    widget._resample_off_radio.setChecked(True)
    widget._memory_eager_radio.setChecked(True)
    widget._untick_blank_channels() if hide_blank else widget._set_all_channels(True)
    widget._load_into_napari()
    return viewer


def test_blank_channel_hidden_by_name(qtbot, monkeypatch) -> None:
    viewer = _load(qtbot, monkeypatch, use_physical=False, hide_blank=True)
    names = [layer.name for layer in viewer.layers]
    assert names == ["sample_GFP"]  # the "blank"-named channel is dropped


def test_a_drop_adds_nothing_until_load(qtbot, monkeypatch) -> None:
    """Dropping a file fills the widget in and leaves the viewer alone.

    The reader returns npe2's null-layer sentinel, so nothing is in the viewer
    until Load puts it there.
    """
    data = np.full((1, 8, 8), 7, dtype=np.uint16)
    _install_nd2(monkeypatch, data, ("C", "Y", "X"))
    _settings.set_use_physical_scale(False)

    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("/data/s.nd2")

    assert viewer.layers == [], "browsing must not add a layer"
    # nd2 drops a single-channel axis, so the file presents as plain YX.
    assert widget._sizes == {"Y": 8, "X": 8}, "but the metadata is read"

    widget._resample_off_radio.setChecked(True)
    widget._memory_eager_radio.setChecked(True)
    widget._set_all_channels(True)
    widget._load_into_napari()

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    # One channel, so nd2 reports no C axis and there is no channel to name.
    assert layer.name == "s"
    assert layer.scale == (1.0, 1.0)
    assert layer.axis_labels == ("Y", "X")
    assert layer.metadata["physical_scale"] == (0.5, 0.5)
    # Load leaves what it added selected, so the units control describes it.
    assert list(viewer.layers.selection) == [layer]


@pytest.mark.parametrize(("currsize", "expected"), [(0, None), (1, 8192)], ids=["cold", "warm"])
def test_max_3d_texture_size_is_none_on_a_cold_cache(monkeypatch, currsize, expected) -> None:
    """A cold cache must not be warmed: that would spawn a throwaway GL canvas.

    A warm cache gives the 3D limit, which is index 1. Index 0 is the 2D one
    and is typically ~8x larger; the stub returns (value, value // 2).
    """
    _stub_texture_sizes(monkeypatch, currsize=currsize, value=16384)
    assert max_3d_texture_size() == expected


@pytest.mark.parametrize(("limit", "note_count"), [(64, 1), (None, 0)], ids=["known-and-exceeded", "unknown"])
def test_an_oversized_volume_is_flagged_and_left_unchanged(qtbot, monkeypatch, limit, note_count) -> None:
    """An oversized volume gets one note. An unknown limit gets none.

    Neither case changes the data.
    """
    monkeypatch.setattr(_widget, "max_3d_texture_size", lambda: limit)
    notes: list[str] = []
    data = np.zeros((1, 4, 128, 128), dtype=np.uint16)
    viewer = _load(qtbot, monkeypatch, use_physical=False, data=data, axes=("C", "Z", "Y", "X"), notes=notes)

    assert len(notes) == note_count
    for note in notes:
        assert "reduced detail" in note
        assert "unchanged" in note
    assert np.asarray(viewer.layers[0].data).shape == (4, 128, 128)


def test_metadata_shows_the_file_shape_without_phantom_axes(qtbot, monkeypatch) -> None:
    """A 512x512 image is not (512, 512, 1, 1, 1).

    The axis line states each axis once, in the file's own order, and says
    nothing about axes the file does not have.
    """
    _install_nd2(monkeypatch, np.zeros((8, 6), dtype=np.uint16), ("Y", "X"), channel_names=())
    widget = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    widget.set_path("/data/sample.nd2")

    axes_line = widget._axes_label.text()
    assert "6 \u00d7 8 pixels" in axes_line
    assert "16-bit" in axes_line
    for absent in ("slice", "frame", "channel", "position"):
        assert absent not in axes_line, f"{absent} is not in this file"
