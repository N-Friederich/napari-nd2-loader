"""Tests for Qt-free loading helpers in napari_nd2_loader._utils."""

from __future__ import annotations

import numpy as np

from napari_nd2_loader import _utils
from napari_nd2_loader._utils import (
    shape_after_zoom,
    available_ram_bytes,
)


def test_shape_after_zoom_matches_what_scipy_computes() -> None:
    """The helper models scipy's rule, including the parts that are inconvenient.

    scipy uses ``int(round(i * z))`` and will return a zero-length axis. Flooring
    at 1 would disagree with the library this models and hide the axes
    ``degenerate_axes`` exists to refuse.
    """
    from scipy.ndimage import zoom

    assert shape_after_zoom((10, 20, 30), [2.0, 1.0, 0.5]) == (20, 20, 15)
    # A shrink that rounds to nothing is reported as nothing, as scipy does.
    assert shape_after_zoom((3,), [0.1]) == (0,)
    assert zoom(np.zeros(3), 0.1).shape == (0,)

    # And the whole rule, checked against scipy rather than restated.
    for shape, factors in [((10, 20, 30), [2.0, 1.0, 0.5]), ((5,), [1.5]), ((4,), [0.125]), ((7,), [1.5])]:
        assert shape_after_zoom(shape, factors) == zoom(np.zeros(shape), factors).shape, (shape, factors)


def test_a_zero_length_axis_is_refused_before_it_reaches_scipy() -> None:
    """Which is why the floor is not needed. The guard catches it first."""
    from napari_nd2_loader._utils import degenerate_axes

    assert degenerate_axes((4,), [0.1]) == [0]


def test_available_ram_bytes_is_none_when_psutil_cannot_answer(monkeypatch) -> None:
    """Unknown has to stay unknown.

    A flat fallback of 8 GiB is something Auto then compares the load estimate
    against as though it were a measurement.
    """
    import psutil

    def raise_error():
        raise psutil.Error("no")

    monkeypatch.setattr(_utils.psutil, "virtual_memory", raise_error)
    assert available_ram_bytes() is None

    def raise_oserror():
        raise OSError("no /proc")

    monkeypatch.setattr(_utils.psutil, "virtual_memory", raise_oserror)
    assert available_ram_bytes() is None


def test_get_reader_accepts_a_pathlib_path() -> None:
    """napari's own PathLike includes Path, and a direct caller may pass one.

    napari and npe2 both call ``os.fspath`` before the reader sees the value, so
    the GUI never exercises this, but a caller using the documented type gets a
    silent refusal that reads as "I cannot open this file".
    """
    from pathlib import Path

    from napari_nd2_loader import get_reader

    assert get_reader(Path("/data/sample.nd2")) is not None
    assert get_reader([Path("/data/sample.nd2")]) is not None
    assert get_reader(Path("/data/sample.tif")) is None
