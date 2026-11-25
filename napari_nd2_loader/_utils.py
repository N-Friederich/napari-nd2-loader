"""Qt-free shared helpers for ND2 loading (importable without a Qt binding)."""

from __future__ import annotations

import numpy as np
import psutil


def max_3d_texture_size() -> int | None:
    """Return ``GL_MAX_3D_TEXTURE_SIZE`` from napari's warm cache, or None.

    For phrasing a message and nothing else. It must never gate a code path, pick a
    default, or decide whether an array is resampled, because it is a best-effort
    read of a private cache.

    Reads the cache rather than calling OpenGL, because a cold
    ``get_max_texture_sizes()`` builds a throwaway canvas. None before the first
    render and None headless.
    """
    try:
        from napari._vispy.utils.gl import get_max_texture_sizes

        if get_max_texture_sizes.cache_info().currsize == 0:
            return None
        # Index 1 is the 3D limit, index 0 the 2D one. A volume is bound by the 3D one.
        size = get_max_texture_sizes()[1]
    except (ImportError, AttributeError, IndexError, TypeError):
        return None
    return int(size) if size else None


def available_ram_bytes() -> int | None:
    """Return currently available system RAM in bytes, or None if it cannot be read.

    None means unknown, and callers must treat it as unknown rather than
    substituting a number: Auto decides whether an eager load fits against this.
    """
    try:
        return int(psutil.virtual_memory().available)
    except (psutil.Error, OSError):
        return None


def estimate_nbytes(shape: tuple[int, ...], dtype) -> int:
    """Estimate the byte size of an array with the given shape and dtype."""
    total = 1
    for s in shape:
        total *= int(s)
    return total * np.dtype(dtype).itemsize


def shape_after_zoom(shape: tuple[int, ...], zoom_factors: list[float]) -> tuple[int, ...]:
    """Integer output shape after per-axis zoom, exactly as ``scipy.ndimage.zoom`` computes it.

    scipy uses ``int(round(i * z))`` per axis and will produce a zero-length one.
    This reproduces that rather than flooring at 1, so it agrees with the library
    it models. An axis heading for 0 or 1 samples is refused by
    ``degenerate_axes`` before scipy sees it.
    """
    return tuple(round(s * z) for s, z in zip(shape, zoom_factors, strict=True))


def degenerate_axes(shape: tuple[int, ...], zoom_factors: list[float]) -> list[int]:
    """Indices of axes a resample cannot describe, so the caller can refuse them.

    An axis of one sample has no extent, and an axis driven down to one sample or
    to none loses the extent it had. Either way no positive spacing keeps the
    distance between the outermost sample centres, so there is no voxel size to
    report afterwards and resizing the axis would mean inventing a number.

    An axis already at a factor of 1 is never degenerate: nothing is asked of it.
    """
    output = shape_after_zoom(shape, zoom_factors)
    return [
        index
        for index, (before, after, factor) in enumerate(zip(shape, output, zoom_factors, strict=True))
        if abs(factor - 1.0) > 1e-12 and (before <= 1 or after <= 1)
    ]


def centre_to_centre_factors(shape: tuple[int, ...], output_shape: tuple[int, ...]) -> list[float]:
    """Per-axis scale factor actually realised by an endpoint-aligned resample.

    ``scipy.ndimage.zoom`` with the default ``grid_mode=False`` maps the input
    index range ``[0, n-1]`` onto the output range ``[0, m-1]``, so the outermost
    sample centres stay where they were and the spacing between them shrinks by
    ``(m-1)/(n-1)``, which is scipy's own step.

    The requested zoom factor ``m/n`` is a different quantity, and rescaling a
    voxel size by it overstates the extent of every upsampled axis: four samples
    2 um apart resampled to eight span 6 um, not 7 um, so the spacing is 6/7 um
    rather than 1 um.

    An axis ``degenerate_axes`` refuses comes back as 1.0, which is what an
    untouched axis is.
    """
    return [
        1.0 if before <= 1 or after <= 1 else (after - 1) / (before - 1)
        for before, after in zip(shape, output_shape, strict=True)
    ]
