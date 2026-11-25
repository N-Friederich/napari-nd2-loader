"""Every axis layout an ND2 file can present, driven through one parametrised load.

ND2's canonical order interleaves C between Z and Y (``TZCYX``), so anything that
slices by offset rather than by name picks the wrong axis. These cases exist so
that trap, and the degenerate layouts around it, are checked as data rather than
as copy-pasted tests.
"""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._registry import METADATA_KEY

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

VOXEL = (2.0, 0.5, 0.5)


@pytest.fixture(autouse=True)
def _isolate_settings():
    _settings.reset_for_testing()
    yield
    _settings.reset_for_testing()


class AxisCase:
    """One file layout and what loading it should produce.

    Args:
        label: Name shown in the test id.
        axes: The file's axis order, as ``nd2.ND2File.sizes`` would report it.
        sizes: Per-axis lengths, in the same order.
        layers: How many layers the load should create -- one per selected
            channel per selected position.
        layer_axes: Axis labels each resulting layer should carry.
        rgb: Whether the layers should be handed to napari as colour images.
    """

    def __init__(self, label, axes, sizes, layers, layer_axes, rgb=False):
        self.label = label
        self.axes = tuple(axes)
        self.sizes = tuple(sizes)
        self.layers = layers
        self.layer_axes = tuple(layer_axes)
        self.rgb = rgb

    @property
    def reported(self) -> tuple[tuple[str, int], ...]:
        """Axes and sizes as ``nd2.ND2File.sizes`` would report them.

        nd2 ends ``sizes`` with ``{k: v for k, v in dims.items() if v != 1}``,
        and derives ``shape`` back out of it, so an acquisition loop with a
        single element leaves both. A file therefore never presents a size-1
        axis, and a case declaring one is describing the acquisition rather than
        the file.
        """
        return tuple((ax, s) for ax, s in zip(self.axes, self.sizes, strict=True) if s != 1)

    @property
    def reported_axes(self) -> tuple[str, ...]:
        return tuple(ax for ax, _ in self.reported)

    @property
    def layer_shape(self) -> tuple[int, ...]:
        """Expected per-layer array shape: what the file reports, minus P and C."""
        dropped = {"P", "C"}
        return tuple(s for ax, s in self.reported if ax not in dropped)


CASES = [
    AxisCase("YX", "YX", (8, 6), 1, "YX"),
    AxisCase("CYX", "CYX", (2, 8, 6), 2, "YX"),
    AxisCase("ZYX", "ZYX", (3, 8, 6), 1, "ZYX"),
    AxisCase("TYX", "TYX", (4, 8, 6), 1, "TYX"),
    AxisCase("TZYX", "TZYX", (2, 3, 8, 6), 1, "TZYX"),
    # C sits between Z and Y in nd2's canonical order: the trap.
    AxisCase("TZCYX", "TZCYX", (2, 3, 2, 8, 6), 2, "TZYX"),
    AxisCase("PZCYX", "PZCYX", (2, 3, 2, 8, 6), 4, "ZYX"),
    AxisCase("PTZCYX", "PTZCYX", (2, 2, 3, 2, 8, 6), 4, "TZYX"),
    # A loop with a single element. nd2 drops the axis rather than reporting it
    # at length 1, so every one of these presents to the widget as plain YX.
    AxisCase("C=1", "CYX", (1, 8, 6), 1, "YX"),
    AxisCase("Z=1", "ZYX", (1, 8, 6), 1, "YX"),
    AxisCase("P=1", "PYX", (1, 8, 6), 1, "YX"),
    AxisCase("T=1", "TYX", (1, 8, 6), 1, "YX"),
    # RGB: S is a colour component, not a coordinate.
    AxisCase("YXS", "YXS", (8, 6, 3), 1, "YX", rgb=True),
    AxisCase("ZYXS", "ZYXS", (3, 8, 6, 3), 1, "ZYX", rgb=True),
    AxisCase("CYXS", "CYXS", (2, 8, 6, 3), 2, "YX", rgb=True),
]


def _load(qtbot, monkeypatch, case, *, physical=False):
    data = np.arange(int(np.prod(case.sizes)), dtype=np.uint16).reshape(case.sizes)
    patch_nd2_file(
        monkeypatch, widget_module, make_nd2_class(data, case.axes, voxel=VOXEL, channel_names=("GFP", "RFP"))
    )
    _settings.get_settings().use_physical_scale = physical

    viewer = FakeViewer()
    widget = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("sample.nd2")
    widget._set_all_positions(True)  # the default is the first position only
    widget._resample_off_radio.setChecked(True)
    widget._set_all_channels(True)
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()
    return widget, viewer


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
def test_layer_count_shape_and_axes(qtbot, monkeypatch, case) -> None:
    """Each layout yields the right number of layers, each the right shape.

    The scale toggle is off here, its default, so every layer is also in pixels.
    """
    _, viewer = _load(qtbot, monkeypatch, case)

    assert len(viewer.layers) == case.layers
    for layer in viewer.layers:
        assert np.asarray(layer.data).shape == case.layer_shape
        assert layer.axis_labels == case.layer_axes
        assert layer.rgb is case.rgb
        # One scale entry per layer dimension, never per array dimension, and
        # each is 1.0: the label-alignment guarantee holds on every layout.
        assert tuple(layer.scale) == (1.0,) * len(case.layer_axes)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
def test_physical_scale_is_recorded_for_the_spatial_axes(qtbot, monkeypatch, case) -> None:
    """Z/Y/X carry the file's voxel size. Every other axis has none, and records None.

    None, not 1.0. A time axis has no length in microns, and writing a plausible
    number into the contract that exists to preserve the truth is the same defect
    as inventing a voxel size for an uncalibrated Z.
    """
    _, viewer = _load(qtbot, monkeypatch, case)

    expected = tuple({"Z": VOXEL[0], "Y": VOXEL[1], "X": VOXEL[2]}.get(ax) for ax in case.layer_axes)
    for layer in viewer.layers:
        assert layer.metadata["physical_scale"] == expected


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
def test_toggle_on_gives_the_physical_scale_on_every_layout(qtbot, monkeypatch, case) -> None:
    """With the toggle on, every layout gets the physical scale instead.

    ``layer.scale`` cannot hold None, so an axis with no physical size shows 1.0
    there. The metadata keeps the None.
    """
    _, viewer = _load(qtbot, monkeypatch, case, physical=True)

    for layer in viewer.layers:
        stored = layer.metadata["physical_scale"]
        assert tuple(layer.scale) == tuple(1.0 if s is None else s for s in stored)


@pytest.mark.parametrize("case", [c for c in CASES if "C" in c.axes], ids=lambda c: c.label)
def test_channel_layers_are_named_after_their_channel(qtbot, monkeypatch, case) -> None:
    """Channel identity has to survive the split, or the layers are unusable."""
    _, viewer = _load(qtbot, monkeypatch, case)

    names = [layer.name for layer in viewer.layers]
    channel_count = case.sizes[case.axes.index("C")]
    if channel_count == 1:
        # nd2 does not report a single-channel axis, so there is no channel to
        # name and the layer carries the file stem alone.
        assert names == ["sample"], names
        return
    for channel_name in ("GFP", "RFP")[:channel_count]:
        assert any(name.endswith(channel_name) for name in names), names


@pytest.mark.parametrize("case", [c for c in CASES if "P" in c.axes], ids=lambda c: c.label)
def test_position_layers_are_named_after_their_position(qtbot, monkeypatch, case) -> None:
    """Same for multi-position files, which otherwise produce indistinguishable layers."""
    _, viewer = _load(qtbot, monkeypatch, case)

    names = [layer.name for layer in viewer.layers]
    position_count = case.sizes[case.axes.index("P")]
    if position_count == 1:
        assert not any("pos" in name for name in names), names
        return
    for index in range(position_count):
        assert any(f"pos{index}" in name for name in names), names


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
def test_the_lazy_path_produces_the_same_shapes(qtbot, monkeypatch, case) -> None:
    """Dask mode must agree with eager mode about what the file contains."""
    data = np.arange(int(np.prod(case.sizes)), dtype=np.uint16).reshape(case.sizes)
    patch_nd2_file(
        monkeypatch, widget_module, make_nd2_class(data, case.axes, voxel=VOXEL, channel_names=("GFP", "RFP"))
    )

    viewer = FakeViewer()
    widget = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("sample.nd2")
    widget._set_all_channels(True)
    widget._set_all_positions(True)  # the default is the first position only
    widget._memory_lazy_radio.setChecked(True)  # force lazy
    widget._load_into_napari()

    assert len(viewer.layers) == case.layers
    for layer in viewer.layers:
        assert np.asarray(layer.data).shape == case.layer_shape
        assert layer.axis_labels == case.layer_axes


def _layer_for(viewer, *, position: int, channel: int):
    """The layer of one (position, channel), whatever order the list is in."""
    for layer in viewer.layers:
        record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY, {})
        if record.get("position_index") == position and record.get("channel_index") == channel:
            return layer
    raise AssertionError(f"no layer for position {position} channel {channel}")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
def test_the_channel_split_selects_the_right_pixels(qtbot, monkeypatch, case) -> None:
    """The C axis must be indexed by name, not by offset.

    With C interleaved between Z and Y, slicing at a fixed position would return
    another axis' data -- and still produce plausibly shaped layers, which is why
    this is checked against the source array rather than against a shape.
    """
    data = np.arange(int(np.prod(case.sizes)), dtype=np.uint16).reshape(case.sizes)
    patch_nd2_file(
        monkeypatch, widget_module, make_nd2_class(data, case.axes, voxel=VOXEL, channel_names=("GFP", "RFP"))
    )

    viewer = FakeViewer()
    widget = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("sample.nd2")
    widget._set_all_positions(True)  # the default is the first position only
    widget._resample_off_radio.setChecked(True)
    widget._set_all_channels(True)
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()

    # Against what the file reports, not against what the acquisition ran: nd2
    # drops a size-1 axis, so the array the widget is handed has lost it too.
    expected = data.reshape(tuple(size for size in case.sizes if size != 1))
    remaining = list(case.reported_axes)
    if "P" in remaining:
        expected = np.take(expected, 0, axis=remaining.index("P"))
        remaining = [ax for ax in remaining if ax != "P"]
    if "C" in remaining:
        expected = np.take(expected, 0, axis=remaining.index("C"))

    # Found by its record, not by its index. The layer list is ordered so that
    # (position 0, channel 0) is the layer napari draws on top, which is the LAST
    # entry of viewer.layers rather than the first.
    mine = _layer_for(viewer, position=0, channel=0)
    np.testing.assert_array_equal(np.asarray(mine.data), expected)
