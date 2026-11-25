"""Opt-in checks against real .nd2 files, using nd2 itself as ground truth.

Skipped unless ``ND2_TEST_FILES`` names files or directories to read. No .nd2 is
committed -- the ones this was written against are either private data or come
from nd2's own sample set, which carries no licence statement and so cannot be
redistributed.

    ND2_TEST_FILES=~/data/nd2 pytest tests/test_real_files.py

Set ``ND2_MAX_LOAD_GIB`` to cap how much a single test will materialise. Files
above it are skipped rather than swapping the machine (default 1.5).

The rest of the suite drives stand-ins, which is what keeps it fast and
hermetic. This is the other half: the stand-ins encode what this project believes
nd2 does, and only a real file can contradict that.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import nd2
import numpy as np
import pytest

from ._fakes import FakeViewer

MAX_LOAD_GIB = float(os.environ.get("ND2_MAX_LOAD_GIB", "1.5"))


#: Where scripts/download_samples.py puts what it fetches. Searched when
#: ND2_TEST_FILES says nothing, because a sample sitting on disk that no test
#: looks at is the same as no sample.
SAMPLE_DIR = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader"


def _discover() -> list[str]:
    """Files named by ND2_TEST_FILES, expanding directories one level.

    Falls back to the fetched sample directory, so these run for anyone who has
    run the fetcher rather than only for someone who also sets the variable.
    """
    raw = os.environ.get("ND2_TEST_FILES", "").strip()
    if not raw:
        return [str(p) for p in sorted(SAMPLE_DIR.glob("*.nd2"))]
    found: list[Path] = []
    for entry in raw.replace(",", os.pathsep).split(os.pathsep):
        if not entry.strip():
            continue
        target = Path(entry.strip()).expanduser()
        if target.is_dir():
            found.extend(sorted(target.glob("*.nd2")))
        elif target.is_file():
            found.append(target)
    return [str(p) for p in found]


FILES = _discover()

pytestmark = pytest.mark.skipif(
    not FILES,
    reason="set ND2_TEST_FILES to a file or directory of .nd2 files to run these",
)


@pytest.fixture
def widget(qtbot):
    from napari_nd2_loader._widget import ND2ReaderWidget

    made = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(made)
    return made


def _open_handles(path: str) -> list[str]:
    """Paths this process holds open whose basename matches ``path``."""
    psutil = pytest.importorskip("psutil")
    wanted = Path(path).name
    return [f.path for f in psutil.Process().open_files() if Path(f.path).name == wanted]


@pytest.mark.parametrize("path", FILES, ids=lambda p: Path(p).name[:45])
def test_browsing_reads_metadata_and_no_pixels(widget, path) -> None:
    """Every metadata field the widget shows must match what nd2 reports."""
    with nd2.ND2File(path) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}
        axes = list(handle.sizes.keys())
        names = [c.channel.name for c in handle.metadata.channels] if handle.metadata else []
        voxel = handle.voxel_size()
        dtype = np.dtype(handle.dtype)
        calibrated = tuple(handle.metadata.channels[0].volume.axesCalibrated)

    widget.set_path(path)

    assert widget._sizes == sizes
    assert widget._axes == axes
    assert widget._channel_names == names
    assert np.dtype(widget._dtype) == dtype

    # An axis the file marks uncalibrated must be unknown, not the 1.0 that
    # voxel_size() substitutes for it.
    per_axis = (
        ("X", calibrated[0], voxel.x),
        ("Y", calibrated[1], voxel.y),
        ("Z", calibrated[2], voxel.z),
    )
    for axis, flag, reported in per_axis:
        if flag:
            assert widget._voxel_um[axis] == pytest.approx(reported)
        else:
            assert widget._voxel_um[axis] is None, f"{axis} is uncalibrated but was recorded as a number"

    assert _open_handles(path) == [], "browsing must not leave the file open"


@pytest.mark.parametrize("path", FILES, ids=lambda p: Path(p).name[:45])
def test_loading_matches_nd2(widget, path) -> None:
    """One position, every channel, compared against the file."""
    from napari_nd2_loader._widget import imagecodecs_available

    with nd2.ND2File(path) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}
        names = [c.channel.name for c in handle.metadata.channels] if handle.metadata else []
        dtype = np.dtype(handle.dtype)
        nbytes = handle.nbytes
        legacy = bool(handle.is_legacy)

    if legacy and not imagecodecs_available():
        # Reading the frames genuinely cannot work here. That the widget says so
        # instead of raising is covered in test_error_handling.py, which does not
        # need a real legacy file.
        pytest.skip("legacy file and no imagecodecs; install napari-nd2-loader[legacy] to include it")
    if nbytes / 1024**3 > MAX_LOAD_GIB:
        pytest.skip(f"{nbytes / 1024**3:.1f} GiB is over the {MAX_LOAD_GIB} GiB budget")

    widget.set_path(path)
    widget._set_all_channels(True)
    for index, box in enumerate(widget._position_checkboxes):
        box.setChecked(index == 0)
    widget._memory_eager_radio.setChecked(True)

    widget._load_into_napari()
    added = list(widget.viewer.layers)

    assert len(added) == sizes.get("C", 1)

    spatial = [a for a in widget._axes if a not in ("P", "C")]
    want_shape = tuple(sizes[a] for a in spatial)
    # S is a colour component, not a coordinate: it is in the array but carries
    # no scale entry and no axis label.
    layer_axes = [a for a in spatial if a != "S"]
    for layer in added:
        assert tuple(np.asarray(layer.data).shape) == want_shape
        assert np.dtype(np.asarray(layer.data).dtype) == dtype
        stored = layer.metadata.get("physical_scale")
        assert stored is not None
        assert len(stored) == len(layer_axes)
        assert tuple(layer.scale) == (1.0,) * len(layer_axes), "pixel units are the default"

    if sizes.get("C", 1) > 1:
        joined = " ".join(layer.name for layer in added)
        for name in names:
            assert name in joined


@pytest.mark.parametrize("path", FILES[:6], ids=lambda p: Path(p).name[:45])
def test_no_handle_survives_clearing_the_layers(widget, path) -> None:
    """A lazy load opens the file in a context manager and leaves nothing open.

    Not "closing releases the handle": with ``LAZY_KWARGS`` there is no
    resource-backed wrapper, so the ``with nd2.ND2File(...)`` block has already
    closed the file by the time the layers are in the viewer. What this pins is
    that the load path uses that block at all. The clear and the close
    are the state a user reaches afterwards, and no handle may appear there
    either.
    """
    with nd2.ND2File(path) as handle:
        nbytes = handle.nbytes
    if nbytes / 1024**3 > MAX_LOAD_GIB:
        pytest.skip(f"{nbytes / 1024**3:.1f} GiB is over the {MAX_LOAD_GIB} GiB budget")

    widget.set_path(path)
    widget._set_all_channels(True)
    for index, box in enumerate(widget._position_checkboxes):
        box.setChecked(index == 0)
    widget._memory_lazy_radio.setChecked(True)
    widget._load_into_napari()

    widget.viewer.layers.clear()
    widget.close()
    gc.collect()

    assert _open_handles(path) == []


# --------------------------------------------------------------------------
# The time axis, against a real file.
#
# No acquisition on hand has a T axis, so everything about T is otherwise pinned
# against stand-ins alone. These run against header_test1.nd2
# (T=7 Z=3 C=2 Y=520 X=696) when it is present.
#
#   python scripts/download_samples.py
#   ND2_TEST_FILES=.data/napari-nd2-loader pytest tests/test_real_files.py
#
# They skip cleanly when it is absent, like the rest of this module.
# --------------------------------------------------------------------------


def _has_time_axis(path: str) -> bool:
    """Whether the file carries a T axis, closing the handle either way."""
    try:
        with nd2.ND2File(path) as handle:
            return "T" in handle.sizes
    except Exception:
        return False


TIME_FILES = [p for p in FILES if _has_time_axis(p)]

timeseries = pytest.mark.skipif(
    not TIME_FILES,
    reason="no ND2 with a T axis in ND2_TEST_FILES (run scripts/download_samples.py)",
)


@pytest.fixture(params=TIME_FILES, ids=lambda p: Path(p).name[:45])
def time_file(request):
    return request.param


@timeseries
def test_a_time_axis_never_receives_a_spatial_unit(widget, time_file) -> None:
    """A time axis is not a spatial axis, on a real timelapse rather than a stand-in."""
    from napari.components import ViewerModel

    from napari_nd2_loader import _settings

    widget.set_path(time_file)
    widget.viewer = ViewerModel()
    widget._memory_lazy_radio.setChecked(True)
    _settings.set_use_physical_scale(True)
    widget._units_physical_radio.setChecked(True)
    try:
        widget._load_into_napari()
        layer = widget.viewer.layers[0]
        labels = tuple(str(a) for a in layer.axis_labels)
        # Deliberately NOT calling _sync_layer_units by hand. Doing that pins the
        # helper and passes even with the load path's own labelling disabled,
        # which is what a user actually gets.
        units = {label: str(unit) for label, unit in zip(labels, layer.units, strict=True)}
    finally:
        _settings.reset_for_testing()

    assert units["T"] == "pixel", units
    for axis in ("Z", "Y", "X"):
        assert units[axis] == "micrometer", units
    assert layer.metadata["physical_scale"][labels.index("T")] is None


@timeseries
def test_the_axis_labels_and_slider_extent_match_the_file(widget, time_file) -> None:
    from napari.components import ViewerModel

    with nd2.ND2File(time_file) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}

    widget.set_path(time_file)
    widget.viewer = ViewerModel()
    widget._memory_lazy_radio.setChecked(True)
    widget._load_into_napari()

    layer = widget.viewer.layers[0]
    labels = tuple(str(a) for a in layer.axis_labels)
    assert labels == ("T", "Z", "Y", "X")
    assert np.asarray(layer.data).shape[labels.index("T")] == sizes["T"]
    # The slider has to reach the last timepoint, not one short of it.
    assert int(widget.viewer.dims.nsteps[labels.index("T")]) == sizes["T"]


@timeseries
def test_the_dask_chunking_is_one_frame(widget, time_file) -> None:
    """A frame is every channel at once, which is what the per-plane figure reads.

    Stated in terms of the file's own sizes rather than a second ``to_dask()``
    call. Comparing the widget's chunk against nd2's answer puts the same
    expression on both sides, so the test moves with whatever nd2 chunks by
    instead of saying what a frame is. The axes that index frames step one at a
    time. The axes inside a frame arrive whole.
    """
    with nd2.ND2File(time_file) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}

    widget.set_path(time_file)

    # S is a colour component of a pixel, so it is inside the frame too.
    whole = ("C", "Y", "X", "S")
    expected = tuple(size if axis in whole else 1 for axis, size in sizes.items())
    assert widget._dask_chunk == expected, dict(zip(sizes, widget._dask_chunk or (), strict=False))
    # The other half of the per-plane figure: the channel count the widget shows
    # has to be the one the chunk was measured against.
    assert int(widget._sizes["C"]) == sizes["C"]


@timeseries
def test_resampling_leaves_the_time_axis_alone(widget, time_file) -> None:
    """Isotropic and custom both act on Z, Y and X. T is not a spatial axis."""
    with nd2.ND2File(time_file) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}

    widget.set_path(time_file)
    axes = widget._array_axes()
    shape = tuple(sizes[ax] for ax in axes)

    widget._resample_iso_radio.setChecked(True)
    iso = widget._isotropic_zoom(axes, shape)
    assert iso[axes.index("T")] == 1.0, dict(zip(axes, iso, strict=True))

    widget._resample_iso_radio.setChecked(False)
    widget._resample_custom_radio.setChecked(True)
    # Targets that would move every spatial axis, so a T of 1.0 is a decision
    # rather than the initial value nothing wrote to.
    for spin, value in ((widget._target_z_spin, 9), (widget._target_y_spin, 260), (widget._target_x_spin, 348)):
        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)
    manual = widget._manual_zoom(shape, axes)
    as_map = dict(zip(axes, manual, strict=True))
    assert as_map["T"] == 1.0, as_map
    assert as_map["Z"] != 1.0 and as_map["Y"] != 1.0 and as_map["X"] != 1.0, as_map


@timeseries
def test_the_isotropic_path_end_to_end_on_a_real_anisotropic_stack(widget, time_file) -> None:
    """Z is 3.9x the XY voxel here, so endpoint alignment is exercised on real numbers.

    Endpoint alignment means the target is 1 + (n-1) * ratio, not n * ratio, and
    what the layer reports afterwards is the spacing actually achieved.
    """
    with nd2.ND2File(time_file) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}
        voxel = handle.voxel_size()

    ratio = voxel.z / voxel.x
    assert ratio > 3, f"this file is meant to be anisotropic, ratio {ratio}"

    widget.set_path(time_file)
    axes = widget._array_axes()
    shape = tuple(sizes[ax] for ax in axes)
    widget._resample_iso_radio.setChecked(True)
    zoom = widget._isotropic_zoom(axes, shape)

    z_index = axes.index("Z")
    before = sizes["Z"]
    after = round(before * zoom[z_index])
    assert after == round(1 + (before - 1) * ratio), (before, after, ratio)

    from napari_nd2_loader._utils import centre_to_centre_factors

    out_shape = tuple(round(s * z) for s, z in zip(shape, zoom, strict=True))
    achieved = voxel.z / centre_to_centre_factors(shape, out_shape)[z_index]
    # Cubic to within the rounding of an integer sample count, and no further.
    # The gap count is rounded by at most half a gap, so the relative residual
    # cannot exceed 0.5 / (out - 1). This file has 3 planes, so that bound is
    # 6.25% and the achieved 0.125 um against 0.1286 um sits inside it at 2.8%.
    # A tighter claim than the arithmetic supports would be a wrong one.
    bound = 0.5 / (after - 1)
    assert abs(achieved - voxel.x) / voxel.x <= bound, (achieved, voxel.x, bound)
    # And the extent between the outermost sample centres is preserved exactly.
    assert (after - 1) * achieved == pytest.approx((before - 1) * voxel.z)
