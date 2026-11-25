"""Reading ND2 files and deciding how to load them, with no Qt anywhere.

Everything here runs headless. The reader imports it, and the reader has no
viewer, no dialog and no event loop. The dock widget imports the same functions,
so the two cannot drift into disagreeing about what a file says or about which
loading strategy a selection deserves.

Importing this module pulls in nd2, numpy and napari, and none of those pulls in
a Qt binding.
"""

from __future__ import annotations

import os
import enum
import math
import logging
import importlib.util
from typing import Any, NamedTuple
from pathlib import Path
from collections import Counter
from collections.abc import Mapping, Sequence

import nd2
import numpy as np

from ._utils import estimate_nbytes, available_ram_bytes

#: Named for the package, so a user can silence or raise it like any other.
logger = logging.getLogger("napari_nd2_loader")


def _suppressed(what: str, exc: BaseException, *, expected: bool = False) -> None:
    """Record something that was caught and deliberately not re-raised.

    A broad ``except`` that writes nothing hides whatever it caught, so
    everything caught broadly in this package passes through here.

    Args:
        what: What was being attempted, in the imperative.
        exc: The exception that was caught.
        expected: True for a per-file fallback that ordinary files reach, which
            belongs at debug. False for anything that indicates the code and the
            library it calls have stopped agreeing, which belongs at warning.
    """
    logger.log(
        logging.DEBUG if expected else logging.WARNING,
        "napari-nd2-loader could not %s: %s: %s",
        what,
        type(exc).__name__,
        exc,
    )


def _safe_voxel_sizes_um(nd2_file: nd2.ND2File) -> dict[str, float | None]:
    """Return the per-axis voxel size in microns, or None where the file is silent.

    None means "this axis was never calibrated" and is distinguishable from 1.0,
    which is a real one-micron step. Anything derived from these numbers has to
    tell the difference: a ratio computed against an assumed 1.0 invents a
    resampling factor out of nothing.

    Unknown is per-axis. A stack with no Z calibration usually still has a genuine
    XY pixel size, and discarding that would throw away what the file does have.

    Non-positive and non-finite sizes are unknown too. A zero step divides by zero
    when used as a ratio and a negative one flips the axis, so both are the same
    defect as a missing value.
    """
    out: dict[str, float | None] = {"Z": None, "Y": None, "X": None}
    try:
        voxel = nd2_file.voxel_size()
    except Exception as exc:
        _suppressed("read the file's voxel size", exc, expected=True)
        return out

    calibrated = _axes_calibrated(nd2_file)

    for axis, attribute in (("Z", "z"), ("Y", "y"), ("X", "x")):
        if calibrated.get(axis) is False:
            # The file says outright that this axis was never calibrated, and
            # voxel_size() still hands back 1.0 for it. Taking that at face value
            # gives a 2D acquisition a one-micron Z step it never had.
            continue
        raw = getattr(voxel, attribute, None)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            out[axis] = value
    return out


def _axes_calibrated(nd2_file: nd2.ND2File) -> dict[str, bool | None]:
    """Per-axis calibration flags from the file, or None where it does not say.

    nd2 exposes ``axesCalibrated`` on a channel's volume metadata as a triple in
    (X, Y, Z) order, matching ``axesCalibration`` and ``voxel_size()``. It is the
    only way to tell a real one-micron step from the 1.0 that ``voxel_size()``
    substitutes for an uncalibrated axis: ``rois.nd2`` in nd2's own sample set
    reports ``(False, False, False)`` with a voxel size of ``1.0, 1.0, 1.0``.

    None per axis when the file, or this version of nd2, does not carry the flag,
    so a missing flag is "no information" rather than "uncalibrated".
    """
    unknown: dict[str, bool | None] = {"X": None, "Y": None, "Z": None}
    try:
        channels = nd2_file.metadata.channels
        flags = channels[0].volume.axesCalibrated
    except Exception as exc:
        _suppressed("read the file's per-axis calibration flags", exc, expected=True)
        return unknown
    if flags is None:
        return unknown
    try:
        x, y, z = (bool(flag) for flag in tuple(flags)[:3])
    except (TypeError, ValueError):
        return unknown
    return {"X": x, "Y": y, "Z": z}


class Strategy(NamedTuple):
    """How the next Load behaves, and every number said about it.

    One value, consumed by the memory line, the summary line, the resampling
    group's enabled state and the result shape -- so they cannot disagree.
    """

    mode: str
    """``"lazy"`` or ``"eager"``."""
    reason: str
    """The sentence shown under the Memory radios."""
    eager_bytes: int
    """What an eager load of the current selection would cost."""
    free_bytes: int | None
    """Free system memory when this was resolved, or None if it could not be read."""
    plane_bytes: int
    """What one displayed plane costs to read, from the file's real dask chunking.

    Per READ, not per layer. nd2 chunks a whole frame across every channel, so
    the per-channel layers of one file share the read rather than each paying for
    it."""
    stack_bytes: int
    """One 3D stack of one lazy layer, or 0 when the file has no Z axis."""
    layers: int
    """How many layers the current selection produces."""
    lazy_failure: str = ""
    """Why lazy loading is unavailable for this file, or ``""`` while it is available.

    Set when ``to_dask()`` has already been tried and raised. It is the reason
    Auto and Lazy stop resolving to ``"lazy"``: there is no lazy path left to
    resolve to, and continuing to offer one would describe a load that cannot
    happen. Carried on Strategy rather than kept beside it so the memory line,
    the summary line and the load all read the same fact."""

    insert_bytes: int = 0
    """What loading this selection costs before anything is on screen.

    A lazy load is not free. napari materialises a display slice per layer as it
    inserts it. The BLOCKS it reads are the same whatever the layer count,
    because every per-channel layer of one position sits on the same chunk keys.
    What each layer KEEPS of those blocks is the rest of the figure: the
    per-channel ``np.take`` and dask's finalize each leave a single-channel plane
    in napari's cache, per read, per layer."""


#: How every lazy array in this package is built, and it is not nd2's default.
#:
#: ``to_dask()`` defaults to ``wrapper=True``, which returns a
#: ResourceBackedDaskArray that reopens the file on demand. That wrapper
#: segfaults the process under concurrent computes, and napari slices lazy layers
#: from its own worker. resource-backed-dask-array's own README says it was
#: written for single-process and possibly single-threaded use.
#:
#: ``copy=True`` is what makes the plain array safe to hand out: without it a
#: block is a view into a mapping that is about to be closed.
LAZY_KWARGS = {"wrapper": False, "copy": True}


#: Axes that have a physical size in the file. Everything else -- T, and the RGB
#: sample axis when it is not handed to napari as colour -- has no length in
#: microns, so it records None rather than a placeholder 1.0 and it is never
#: labelled with a spatial unit.
_SPATIAL_AXES = frozenset({"Z", "Y", "X"})


#: Layer kinds a user draws on top of an image, in the image's coordinates. They
#: carry no voxel size of their own, so nothing here can rescale them with the
#: image, and leaving them behind moves them off the features they mark.
_ANNOTATION_KINDS = frozenset({"labels", "points", "shapes", "vectors", "tracks", "surface"})


#: What to install to read JPEG2000-era ND2 files. nd2 puts imagecodecs behind
#: its own `legacy` extra, and this plugin forwards to it, so the actionable
#: instruction is this extra rather than the bare package nd2 names.
_LEGACY_HINT = (
    "this is a legacy (JPEG2000-era) ND2 file, which needs a JPEG2000 decoder. "
    'Install it with: pip install "napari-nd2-loader[legacy]", or ask whoever installed napari for you.'
)


def _missing_imagecodecs(exc: BaseException) -> bool:
    """Whether ``exc`` is nd2 reporting that imagecodecs is not installed.

    nd2 re-raises as ``ModuleNotFoundError`` with the original message folded in,
    so the module name is checked on the exception and in the text -- the former
    is absent once nd2 has wrapped it.
    """
    if not isinstance(exc, ModuleNotFoundError):
        return False
    return getattr(exc, "name", None) == "imagecodecs" or "imagecodecs" in str(exc)


def imagecodecs_available() -> bool:
    """Whether the JPEG2000 decoder for legacy ND2 files can be imported."""
    return importlib.util.find_spec("imagecodecs") is not None


def _describe_file_error(path: str, exc: BaseException) -> str:
    """Phrase a file-open failure in terms of the file, not the exception class.

    nd2 signals unreadable input three unrelated ways -- ``OSError`` for content
    it does not recognise, ``FileNotFoundError`` for a missing path, and
    ``struct.error`` for a truncated header. ``struct.error`` is not an
    ``OSError``, so catching by type would quietly miss truncation, which is
    exactly the case a half-written acquisition produces.

    A fourth case is not a broken file at all: a legacy file whose frames need
    imagecodecs. nd2 raises that only when a frame is read, and its message says
    to install imagecodecs, which is right but not what someone who installed
    this plugin should type. It gets its own sentence.
    """
    name = Path(path).name or path
    detail = str(exc).strip() or type(exc).__name__
    if isinstance(exc, FileNotFoundError):
        return f"'{name}' could not be read: the file does not exist."
    if _missing_imagecodecs(exc):
        return f"'{name}' could not be read: {_LEGACY_HINT}"
    return f"'{name}' could not be read as an ND2 file: {detail}"


def _format_voxel(value: float | None) -> str:
    """Render one voxel size for the metadata panel, without inventing a number.

    An axis the file never calibrated reads "uncalibrated" rather than a plausible
    number, because nd2 substitutes 1.0 there and 1.0 is a real step size.
    """
    return "uncalibrated" if value is None else f"{value:.4g}"


def _uncalibrated_axes(voxel_um: dict[str, float | None], axes: list[str]) -> list[str]:
    """Spatial axes present in ``axes`` for which the file carries no voxel size."""
    return [ax for ax in ("Z", "Y", "X") if ax in axes and voxel_um.get(ax) is None]


def _scaled_voxel(voxel: float | None, zoom_factor: float) -> float | None:
    """Effective voxel size after a resample, or None if the axis was never calibrated."""
    return None if voxel is None else voxel / zoom_factor


def _safe_channel_names(metadata, c_count: int) -> list[str]:
    names: list[str] = []
    try:
        channels = getattr(metadata, "channels", None)
        if channels:
            for ch in channels:
                name = getattr(ch, "channel", None)
                if name is not None:
                    name = getattr(name, "name", None)
                if not name:
                    name = getattr(ch, "name", None)
                names.append(str(name) if name else "")
    except Exception as exc:
        _suppressed("read the names the file records", exc, expected=True)
        names = []

    if len(names) < c_count:
        names.extend([f"ch{i}" for i in range(len(names), c_count)])
    return names[:c_count]


def _safe_channel_spectra(metadata, c_count: int) -> tuple[list[float | None], list[tuple[int, int, int] | None]]:
    """Each channel's emission wavelength in nm and its NIS-Elements display colour.

    Read once with the file open, beside the names, so the colour rule works from
    facts and never reopens a file. nd2 hands over ``emissionLambdaNm`` as a float
    for a real probe and as None or a sentinel (1.0 for a channel acquired with no
    probe) otherwise; the sentinel is kept as read and judged by
    ``usable_emission``. The colour is what NIS-Elements displayed at the
    microscope, kept for its white-means-transmitted-light signal and as a
    tie-breaker, never as the colour itself.

    Padded and truncated to the channel count exactly as the names are, so the
    three lists always line up by index.
    """
    emission: list[float | None] = []
    colors: list[tuple[int, int, int] | None] = []
    try:
        for entry in getattr(metadata, "channels", None) or []:
            meta = getattr(entry, "channel", None)
            nm = getattr(meta, "emissionLambdaNm", None)
            emission.append(float(nm) if isinstance(nm, (int, float)) and not isinstance(nm, bool) else None)
            color = getattr(meta, "color", None)
            try:
                colors.append((int(color.r), int(color.g), int(color.b)))
            except (AttributeError, TypeError, ValueError):
                colors.append(None)
    except Exception as exc:
        _suppressed("read the wavelengths and colours the file records", exc, expected=True)
        emission, colors = [], []
    emission.extend([None] * (c_count - len(emission)))
    colors.extend([None] * (c_count - len(colors)))
    return emission[:c_count], colors[:c_count]


def format_position_label(index: int, name: str | None) -> str:
    """Format a position with its 0-based index first and acquisition name when recorded."""
    cleaned = " ".join(str(name or "").split())
    if not cleaned or cleaned == f"pos{index}":
        return f"pos{index}"
    return f"pos{index} \u00b7 {cleaned}"


def raw_position_name(index: int, label: str | None) -> str:
    """Extract the acquisition name from a formatted position label, or '' when unnamed."""
    text = " ".join(str(label or "").split())
    prefix = f"pos{index}"
    if not text or text == prefix:
        return ""
    sep = f"{prefix} \u00b7 "
    if text.startswith(sep):
        return text[len(sep) :].strip()
    return text


def _safe_position_names(metadata, p_count: int, experiment=None) -> list[str]:
    """Read position names from the XYPosLoop experiment loop, falling back to metadata."""
    raw: list[str | None] = []
    try:
        for loop in experiment or ():
            loop_type = getattr(loop, "type", None)
            if loop_type != "XYPosLoop" and type(loop).__name__ != "XYPosLoop":
                continue
            params = getattr(loop, "parameters", None)
            points = getattr(params, "points", None)
            if points:
                raw = [getattr(point, "name", None) for point in points]
                break
    except Exception as exc:
        _suppressed("read the position names from the file's experiment loops", exc, expected=True)
        raw = []

    if not raw:
        try:
            positions = getattr(metadata, "fields_of_view", None)
            if positions is None:
                positions = getattr(metadata, "positions", None)
            if positions:
                for pos in positions:
                    name = getattr(pos, "name", None)
                    if not name:
                        name = getattr(pos, "label", None)
                    raw.append(name)
        except Exception as exc:
            _suppressed("read the position names the file records", exc, expected=True)
            raw = []

    return [format_position_label(i, raw[i] if i < len(raw) else None) for i in range(p_count)]


def _optional_float(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


def _safe_experiment(handle):
    """Return ``handle.experiment`` or None if reading experiment loops raises."""
    try:
        return getattr(handle, "experiment", None)
    except Exception as exc:
        _suppressed("read the file's experiment loop metadata", exc, expected=True)
        return None


def _safe_modality_flags(raw_mod: Any) -> list[str]:
    if raw_mod is None:
        return []
    if isinstance(raw_mod, str):
        return [raw_mod] if raw_mod.strip() else []
    if isinstance(raw_mod, enum.Enum):
        val = raw_mod.value
        return [str(val)] if val is not None and str(val).strip() else []
    try:
        items = list(raw_mod)
    except TypeError:
        text = str(raw_mod)
        return [text] if text.strip() else []
    out: list[str] = []
    for flag in items:
        if flag is None:
            continue
        val = flag.value if isinstance(flag, enum.Enum) else flag
        if val is not None:
            text = str(val)
            if text.strip():
                out.append(text)
    return out


def _empty_channel_acquisition() -> dict[str, Any]:
    return {
        "excitation_wavelength_nm": None,
        "emission_wavelength_nm": None,
        "objective_name": None,
        "objective_magnification": None,
        "magnification_source": None,
        "numerical_aperture": None,
        "immersion_refractive_index": None,
        "zoom_magnification": None,
        "modality": [],
    }


def _raw_objective_magnification(handle) -> tuple[float | None, bool]:
    """Read raw top-level ``dObjectiveMag`` from ``handle.unstructured_metadata()``.

    Returns ``(raw_mag, raw_meta_found)``. Modern ``nd2`` reads top-level
    ``dObjectiveMag`` from ``ImageMetadataSeqLV|0['SLxPictureMetadata']`` (or
    ``ImageMetadataSeq|0``); when it is ``<= 0`` (typically ``-1.0``) or absent,
    ``nd2`` falls back to parsing the magnification from ``text_info['optics']``.
    """
    if handle is None:
        return None, False
    getter = getattr(handle, "unstructured_metadata", None)
    if not callable(getter):
        return None, False
    try:
        version = getattr(handle, "version", None)
        include = None
        if isinstance(version, tuple) and len(version) >= 1:
            include = {"ImageMetadataSeqLV|0"} if version >= (3, 0) else {"ImageMetadataSeq|0"}
        try:
            raw = getter(strip_prefix=False, include=include) if include is not None else getter(strip_prefix=False)
        except TypeError:
            try:
                raw = getter(strip_prefix=False)
            except TypeError:
                raw = getter()
    except Exception as exc:
        _suppressed("read raw unstructured metadata for magnification source", exc, expected=True)
        return None, False
    if not isinstance(raw, Mapping):
        return None, False

    pic_meta: Mapping[str, Any] | None = None
    seq_lv = raw.get("ImageMetadataSeqLV|0")
    if isinstance(seq_lv, Mapping):
        slx = seq_lv.get("SLxPictureMetadata")
        pic_meta = slx if isinstance(slx, Mapping) else seq_lv
    if pic_meta is None:
        seq = raw.get("ImageMetadataSeq|0")
        if isinstance(seq, Mapping):
            pic_meta = seq
    if pic_meta is None and ("dObjectiveMag" in raw or "ObjectiveMag" in raw):
        pic_meta = raw
    if pic_meta is None:
        return None, False
    if "dObjectiveMag" in pic_meta:
        return _optional_float(pic_meta.get("dObjectiveMag")), True
    if "ObjectiveMag" in pic_meta:
        return _optional_float(pic_meta.get("ObjectiveMag")), True
    return None, True


def _safe_channel_acquisition(metadata, c_count: int, *, handle=None) -> list[dict[str, Any]]:
    """Per-channel acquisition facts from ``metadata.channels``, with magnification provenance."""
    records: list[dict[str, Any]] = []
    is_legacy = bool(getattr(handle, "is_legacy", False)) if handle is not None else False
    raw_mag, raw_meta_found = (None, False) if is_legacy else _raw_objective_magnification(handle)
    try:
        raw_channels = getattr(metadata, "channels", None) or []
    except Exception as exc:
        _suppressed("read the per-channel acquisition list", exc, expected=True)
        raw_channels = []
    for entry in raw_channels:
        try:
            ch = getattr(entry, "channel", None)
            mic = getattr(entry, "microscope", None)
            try:
                modality = _safe_modality_flags(getattr(mic, "modalityFlags", None))
            except Exception as exc:
                _suppressed("read channel modality flags", exc, expected=True)
                modality = []
            mag = _optional_float(getattr(mic, "objectiveMagnification", None))
            if mag is None:
                mag_source: str | None = None
            elif is_legacy:
                mag_source = "file"
            elif raw_mag is not None:
                mag_source = "file" if raw_mag > 0.0 else "objective name"
            elif raw_meta_found:
                mag_source = "objective name"
            else:
                mag_source = None
            records.append(
                {
                    "excitation_wavelength_nm": _optional_float(getattr(ch, "excitationLambdaNm", None)),
                    "emission_wavelength_nm": _optional_float(getattr(ch, "emissionLambdaNm", None)),
                    "objective_name": _optional_str(getattr(mic, "objectiveName", None)),
                    "objective_magnification": mag,
                    "magnification_source": mag_source,
                    "numerical_aperture": _optional_float(getattr(mic, "objectiveNumericalAperture", None)),
                    "immersion_refractive_index": _optional_float(getattr(mic, "immersionRefractiveIndex", None)),
                    "zoom_magnification": _optional_float(getattr(mic, "zoomMagnification", None)),
                    "modality": modality,
                }
            )
        except Exception as exc:
            _suppressed("read a channel's acquisition facts", exc, expected=True)
            records.append(_empty_channel_acquisition())
    while len(records) < c_count:
        records.append(_empty_channel_acquisition())
    return records[:c_count]


def _safe_text_info(handle) -> dict[str, str]:
    """Per-file Nikon text info (description, date, capturing) verbatim as recorded."""
    out: dict[str, str] = {}
    try:
        raw = getattr(handle, "text_info", None)
        if isinstance(raw, Mapping):
            for key in ("description", "date", "capturing"):
                value = raw.get(key)
                if isinstance(value, str) and value.strip():
                    out[key] = value
    except Exception as exc:
        _suppressed("read the file's Nikon text info", exc, expected=True)
    return out


def layer_acquisition_metadata(
    channel_acquisition,
    channel_index: int,
    text_info: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a fresh per-layer acquisition metadata dict recording magnification provenance."""
    base = (
        dict(channel_acquisition[channel_index])
        if channel_acquisition and 0 <= channel_index < len(channel_acquisition)
        else _empty_channel_acquisition()
    )
    return {
        "excitation_wavelength_nm": base.get("excitation_wavelength_nm"),
        "emission_wavelength_nm": base.get("emission_wavelength_nm"),
        "objective_name": base.get("objective_name"),
        "objective_magnification": base.get("objective_magnification"),
        "magnification_source": base.get("magnification_source"),
        "numerical_aperture": base.get("numerical_aperture"),
        "immersion_refractive_index": base.get("immersion_refractive_index"),
        "zoom_magnification": base.get("zoom_magnification"),
        "modality": list(base.get("modality") or []),
        "text_info": dict(text_info or {}),
    }


def dtype_contrast_range(
    dtype,
    contrast_limits: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Full contrast-slider range for ``dtype``, always wide enough to contain ``contrast_limits``.

    Integer and boolean dtypes span their exact numeric range (e.g. ``(0, 65535)``
    for ``uint16``, ``(0, 255)`` for ``uint8``). Floating-point dtypes use a finite
    range around ``[0, 1]`` and ``contrast_limits`` so Qt sliders never overflow.
    """
    try:
        dt = np.dtype(dtype)
    except TypeError:
        return None
    cl_lo: float | None = None
    cl_hi: float | None = None
    if contrast_limits is not None and len(contrast_limits) == 2:
        try:
            a, b = float(contrast_limits[0]), float(contrast_limits[1])
            if math.isfinite(a) and math.isfinite(b) and a < b:
                cl_lo, cl_hi = a, b
        except (TypeError, ValueError):
            pass

    if np.issubdtype(dt, np.bool_):
        lo, hi = 0.0, 1.0
    elif np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        lo, hi = float(info.min), float(info.max)
    elif np.issubdtype(dt, np.floating):
        if cl_lo is not None and cl_hi is not None:
            span = max(cl_hi - cl_lo, 1.0)
            lo = min(0.0, cl_lo - 2.0 * span)
            hi = max(1.0, cl_hi + 2.0 * span)
        else:
            lo, hi = 0.0, 1.0
    else:
        return None

    if cl_lo is not None and cl_hi is not None:
        lo = min(lo, cl_lo)
        hi = max(hi, cl_hi)
    return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) and lo < hi else None


def apply_contrast_limits_range(layer) -> None:
    """Widen a scalar layer's contrast slider range to its full dtype range without reading pixels."""
    if getattr(layer, "rgb", False) or not hasattr(layer, "contrast_limits_range"):
        return
    data = getattr(layer, "data", None)
    dtype = getattr(data, "dtype", None)
    if dtype is None:
        return
    current = getattr(layer, "contrast_limits", None)
    cl_pair = None
    if current is not None:
        try:
            vals = tuple(float(v) for v in current)
            if len(vals) == 2 and all(math.isfinite(v) for v in vals) and vals[0] < vals[1]:
                cl_pair = vals
        except (TypeError, ValueError):
            cl_pair = None
    full_range = dtype_contrast_range(dtype, cl_pair)
    if full_range is None:
        return
    try:
        layer.contrast_limits_range = full_range
        if cl_pair is not None:
            now = getattr(layer, "contrast_limits", None)
            if now is None or tuple(float(v) for v in now) != cl_pair:
                layer.contrast_limits = cl_pair
    except Exception as exc:
        _suppressed(f"widen contrast slider range for '{getattr(layer, 'name', '?')}'", exc, expected=True)


def _sampled_t_indices(n_t: int) -> list[int]:
    """First, middle, and last timepoint indices, deduplicated in ascending order."""
    if n_t <= 0:
        return []
    return sorted({0, n_t // 2, n_t - 1})


def _percentiles_from_samples(samples: list[np.ndarray]) -> tuple[float, float] | None:
    """1st and 99.5th percentile across sampled planes, falling back cleanly if degenerate."""
    parts = [np.asarray(sample).ravel() for sample in samples if getattr(sample, "size", 0)]
    if not parts:
        return None
    flat = np.concatenate(parts)
    if np.issubdtype(flat.dtype, np.floating):
        flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return None
    lo, hi = (float(v) for v in np.percentile(flat, [1.0, 99.5]))
    if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
        return (lo, hi)
    smin, smax = float(flat.min()), float(flat.max())
    if math.isfinite(smin) and math.isfinite(smax) and smin < smax:
        return (smin, smax)
    return None


def _compute_sampled_plane(sub):
    """Materialise one small pre-insertion contrast sample synchronously."""
    if hasattr(sub, "compute"):
        return np.asarray(sub.compute(scheduler="synchronous"))
    return np.asarray(sub)


def _sample_layer_planes(data, array_axes) -> list[np.ndarray]:
    """Extract subsampled (T in {0, mid, last}, mid Z, ::4, ::4) planes from one per-layer array."""
    shape = getattr(data, "shape", None)
    axes = list(array_axes or ())
    if not shape or len(shape) != len(axes) or any(int(s) <= 0 for s in shape):
        return []
    t_indices = _sampled_t_indices(int(shape[axes.index("T")])) if "T" in axes else [None]
    samples: list[np.ndarray] = []
    for t_idx in t_indices:
        selector = []
        for dim_i, ax in enumerate(axes):
            if ax == "T":
                selector.append(t_idx)
            elif ax in {"Y", "X"}:
                selector.append(slice(None, None, 4))
            else:
                selector.append(int(shape[dim_i]) // 2)
        samples.append(_compute_sampled_plane(data[tuple(selector)]))
    return samples


def sampled_contrast_limits(data, array_axes, *, rgb: bool = False) -> tuple[float, float] | None:
    """Contrast limits (1st, 99.5th percentile) from sampled frames of one layer array.

    Samples first, middle and last T, middle Z (and middle of any other
    non-spatial axis), and every 4th row and column. RGB layers return None so
    true colours are never stretched.
    """
    if rgb:
        return None
    try:
        return _percentiles_from_samples(_sample_layer_planes(data, array_axes))
    except SourceChangedError:
        raise
    except Exception as exc:
        _suppressed("estimate contrast limits from sampled frames", exc, expected=True)
        return None


def sampled_channel_contrast_limits(
    arrays_by_channel: Mapping[int, Sequence[Any]],
    array_axes,
    *,
    rgb: bool = False,
) -> dict[int, tuple[float, float] | None]:
    """Pool sampled planes across all positions being loaded for each channel."""
    wanted = [int(c) for c in arrays_by_channel]
    if not wanted:
        return {}
    if rgb:
        return dict.fromkeys(wanted)
    out: dict[int, tuple[float, float] | None] = {}
    for ch_idx, arrays in arrays_by_channel.items():
        c = int(ch_idx)
        try:
            pooled: list[np.ndarray] = []
            for arr in arrays:
                pooled.extend(_sample_layer_planes(arr, array_axes))
            out[c] = _percentiles_from_samples(pooled)
        except SourceChangedError:
            raise
        except Exception as exc:
            _suppressed("estimate pooled contrast limits across positions", exc, expected=True)
            out[c] = None
    return out


def _sample_position_channel_planes(
    pos_data,
    pos_axes,
    channels: Sequence[int],
) -> dict[int, list[np.ndarray]]:
    """Sample one position's frames once per (T, mid Z) and split per channel."""
    wanted = [int(c) for c in channels]
    if not wanted:
        return {}
    axes = list(pos_axes or ())
    shape = getattr(pos_data, "shape", None)
    if not shape or len(shape) != len(axes) or any(int(s) <= 0 for s in shape):
        return {c: [] for c in wanted}
    if "C" not in axes:
        planes = _sample_layer_planes(pos_data, axes)
        return {c: list(planes) for c in wanted}

    c_size = int(shape[axes.index("C")])
    per_channel: dict[int, list[np.ndarray]] = {c: [] for c in wanted if 0 <= c < c_size}
    if not per_channel:
        return {c: [] for c in wanted}
    t_indices = _sampled_t_indices(int(shape[axes.index("T")])) if "T" in axes else [None]
    kept_axes = [ax for ax in axes if ax in {"C", "Y", "X"}]
    c_pos = kept_axes.index("C")
    for t_idx in t_indices:
        selector = []
        for dim_i, ax in enumerate(axes):
            if ax == "T":
                selector.append(t_idx)
            elif ax == "C":
                selector.append(slice(None))
            elif ax in {"Y", "X"}:
                selector.append(slice(None, None, 4))
            else:
                selector.append(int(shape[dim_i]) // 2)
        frame = _compute_sampled_plane(pos_data[tuple(selector)])
        for c in per_channel:
            per_channel[c].append(np.take(frame, c, axis=c_pos))
    return {c: per_channel.get(c, []) for c in wanted}


def sampled_position_contrast_limits(
    pos_data,
    pos_axes,
    channels,
    *,
    rgb: bool = False,
) -> dict[int, tuple[float, float] | None]:
    """Compute sampled contrast limits for ``channels`` sharing each disk read per frame.

    ND2 chunks every channel of one frame together. Sampling ``pos_data`` once
    per (T, middle Z) frame with every 4th row and column keeps lazy plane reads
    bounded by the sampled frames rather than multiplying by the channel count.
    """
    wanted = [int(c) for c in channels]
    if not wanted:
        return {}
    if rgb:
        return dict.fromkeys(wanted)
    try:
        planes = _sample_position_channel_planes(pos_data, pos_axes, wanted)
        return {c: _percentiles_from_samples(planes.get(c, [])) for c in wanted}
    except SourceChangedError:
        raise
    except Exception as exc:
        _suppressed("estimate shared contrast limits from sampled frames", exc, expected=True)
        return dict.fromkeys(wanted)


def sampled_positions_contrast_limits(
    data_src,
    axes_src: Sequence[str],
    pos_channels: Mapping[int, Sequence[int]],
    *,
    rgb: bool = False,
) -> dict[int, tuple[float, float] | None]:
    """Pool sampled frames across multiple positions per channel, reading each frame once."""
    all_channels = sorted({int(c) for chs in pos_channels.values() for c in chs})
    if not all_channels:
        return {}
    if rgb:
        return dict.fromkeys(all_channels)
    axes = list(axes_src)
    p_in_src = "P" in axes
    p_axis = axes.index("P") if p_in_src else -1
    pos_axes = [ax for ax in axes if ax != "P"]
    pooled: dict[int, list[np.ndarray]] = {c: [] for c in all_channels}
    try:
        for pos_idx, ch_list in pos_channels.items():
            if not ch_list:
                continue
            if p_in_src:
                if pos_idx < 0 or pos_idx >= data_src.shape[p_axis]:
                    continue
                pos_data = data_src[(slice(None),) * p_axis + (pos_idx,)]
            else:
                pos_data = data_src
            planes = _sample_position_channel_planes(pos_data, pos_axes, ch_list)
            for c, samples in planes.items():
                pooled.setdefault(c, []).extend(samples)
        return {c: _percentiles_from_samples(pooled.get(c, [])) for c in all_channels}
    except SourceChangedError:
        raise
    except Exception as exc:
        _suppressed("estimate pooled multi-position contrast limits", exc, expected=True)
        return dict.fromkeys(all_channels)


def _dtype_from_attributes(attributes) -> np.dtype:
    bits = getattr(attributes, "bitsPerComponentInMemory", None)
    if bits is None:
        bits = getattr(attributes, "bitsPerComponentSignificant", None)
    if bits is None:
        bits = getattr(attributes, "bitsPerComponent", None)

    if bits == 8:
        return np.dtype(np.uint8)
    if bits == 16:
        return np.dtype(np.uint16)
    if bits == 32:
        return np.dtype(np.float32)
    return np.dtype(np.uint16)


def channel_labels(channel_names: list[str]) -> list[str]:
    """One display label per SOURCE channel, decided by the whole source list.

    A file is free to give several channels the same name. Left alone, napari's
    own uniquifier numbers the duplicates in the order the layers are ADDED, so
    the number says where in the list a layer landed rather than which channel of
    the file it came from, and loading a different subset gives one channel a
    different number.

    The index is carried in the label instead, and only where it is needed: a
    name the file uses once is shown exactly as the file wrote it. An unnamed
    channel falls back to its index, which already identifies it, and gains a
    bracket only if that fallback collides as well.

    Every label is distinct, which one pass does not give on its own: a file
    naming one channel literally ``Blank [C0]`` beside two called ``Blank``
    produces that label twice, napari's uniquifier fires after all, and the
    bracket then names the wrong source channel. Repeating until the labels are
    distinct closes that, and it terminates because every round appends a
    different index to the members of a clashing group.

    The scope is one file's channel list. Two files with the same stem still
    produce the same layer names, which is a different question.
    """
    labels = [str(name or "").strip() or f"ch{index}" for index, name in enumerate(channel_names)]
    for _round in range(len(labels) + 1):
        counted = Counter(labels)
        if len(counted) == len(labels):
            return labels
        labels = [f"{label} [C{index}]" if counted[label] > 1 else label for index, label in enumerate(labels)]
    return labels  # pragma: no cover - a clash cannot survive one index per member


#: Names NIS-Elements writes for a channel acquired with no probe, which the
#: default load leaves out. Matched WHOLE and case-insensitively against the
#: lower-cased name, never as a substring.
_BLANK_CHANNEL_NAMES = frozenset({"blank", "black"})

#: THE ONE EXCEPTION to the rule above. A file whose channels ALL read blank
#: loads and ticks every one of them, because napari needs at least one layer.
_ALL_BLANK_LOADS_EVERY_CHANNEL = True


def _blank_channel_indices_from_names(channel_names: list[str]) -> set[int]:
    """Which channels read as configured-but-not-acquired, by name alone.

    An empty name counts too: a channel the file did not name is one nobody can
    ask for by name either.

    This reads names and never pixels. A channel genuinely called Blank that
    holds real data is skipped by default and is one click away, the same bargain
    as loading the first of ten positions.
    """
    found = set()
    for index, name in enumerate(channel_names):
        text = str(name or "").strip().lower()
        if not text or text in _BLANK_CHANNEL_NAMES:
            found.add(index)
    return found


# --- how a layer is shown: blending and colour -------------------------------
#
# One rule for the three doors (the reader, Load and Update), so a channel looks
# the same however it arrived and Update adds a channel back in its own colour.

#: Blending of the bottom-most layer of a composite. It paints over whatever is
#: below it, so two positions or two files at one origin never sum.
BASE_BLENDING = "translucent_no_depth"
#: Blending of every other layer of a composite: it adds onto its base.
STACK_BLENDING = "additive"

#: The hues this plugin colours channels with, as napari colormap names, and
#: where each sits on the colour wheel. Gray is the seventh answer and has no
#: angle. Red is deliberately absent: magenta stands in for it, so a red probe
#: beside a green one stays separable for the one man in twelve who cannot tell
#: red from green.
_HUE_ANGLES = {"yellow": 60, "green": 120, "cyan": 180, "blue": 240, "magenta": 300}

#: Where a channel goes when its natural hue is already taken, in order. A
#: far-red channel (above 640 nm) is not in here: it has no colour of its own
#: and picks by distance instead, see ``_far_red_pick``.
_MOVE_LISTS = {
    "blue": ("cyan", "magenta", "yellow"),
    "green": ("yellow", "cyan", "magenta"),
    "magenta": ("yellow", "cyan"),
    "cyan": ("blue", "yellow", "magenta"),
}

#: Hues for channels that record no usable wavelength, in the order they are
#: handed out. For a file where no channel has one this is the whole rule.
_FALLBACK_HUES = ("green", "magenta", "blue", "cyan", "yellow")

#: Whole tokens of a channel name that say transmitted light. Whole tokens and
#: never substrings: BFP, tdTomato, Phalloidin, pHluorin and Transferrin all
#: contain one of these and are fluorescent probes.
_TRANSMITTED_TOKENS = frozenset({"dic", "bf", "brightfield", "tl", "td", "ph", "phase", "trans", "transmitted"})
_TOKEN_SEPARATORS = str.maketrans(dict.fromkeys(" _-/()[]", " "))


def usable_emission(nm: float | None) -> float | None:
    """The wavelength as a number, or None for a sentinel or nothing at all.

    NIS-Elements writes 1.0 for a channel configured with no probe, and a real
    emission sits between 300 and 1000 nm, so anything outside that is read as
    "the file says nothing" rather than as an ultraviolet or infrared probe.
    """
    if isinstance(nm, bool) or not isinstance(nm, (int, float)):
        return None
    return float(nm) if 300.0 <= float(nm) <= 1000.0 else None


def natural_hue(nm: float) -> str:
    """The hue a probe of this emission wavelength has to a person.

    Bins: DAPI, Hoechst, BFP blue; CFP, Cerulean and mTurquoise cyan; GFP,
    FITC, YFP green; everything from Cy3 to Texas Red magenta, the standing
    stand-in for red; and far red, Cy5 and beyond, magenta too because it has
    no colour of its own, which is why it is the first to move.

    The blue/cyan bound is 470 nm so CFP (475 nm) and mTurquoise (474 nm) sit
    in cyan while Alexa 405 (421 nm), BFP (448 nm), DAPI and Hoechst (461 nm)
    sit in blue.
    """
    if nm <= 470:
        return "blue"
    if nm <= 500:
        return "cyan"
    if nm <= 545:
        return "green"
    return "magenta"


def _hue_distance(a: int, b: int) -> int:
    """Angular distance on the colour wheel, 0 to 180."""
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def _far_red_pick(used: set[str]) -> str:
    """Pick a contrasting hue for a far-red channel whose magenta is taken.

    Among the free hues of cyan and yellow, the one farthest from every hue in
    use (largest minimum distance), then the one farthest in total, then cyan
    before yellow. Gray when neither is free.
    """
    free = [hue for hue in ("cyan", "yellow") if hue not in used]
    if not free:
        return "gray"
    taken = [_HUE_ANGLES[hue] for hue in used if hue in _HUE_ANGLES]

    def score(hue: str) -> tuple[int, int, int]:
        distances = [_hue_distance(_HUE_ANGLES[hue], angle) for angle in taken]
        return (min(distances) if distances else 360, sum(distances), -("cyan", "yellow").index(hue))

    return max(free, key=score)


def _nis_hue_angle(color: tuple[int, int, int] | None) -> float:
    """The hue angle of an NIS colour, 0 to 360, or 360 for none or a gray."""
    if not color:
        return 360.0
    r, g, b = (float(value) / 255.0 for value in color)
    high, low = max(r, g, b), min(r, g, b)
    if high == low:
        return 360.0
    if high == r:
        angle = 60.0 * ((g - b) / (high - low))
    elif high == g:
        angle = 60.0 * (2.0 + (b - r) / (high - low))
    else:
        angle = 60.0 * (4.0 + (r - g) / (high - low))
    return angle % 360.0


def is_transmitted_light(name: str, emission_nm: float | None, nis_color: tuple[int, int, int] | None) -> bool:
    """Transmitted light is a channel with no usable emission AND a sign.

    The sign is a white NIS colour or a whole token of the name from the closed
    list. A DIC channel that also records an emission wavelength is treated as
    the fluorescence channel it claims to be.
    """
    if usable_emission(emission_nm) is not None:
        return False
    if nis_color is not None and tuple(nis_color) == (255, 255, 255):
        return True
    tokens = str(name or "").translate(_TOKEN_SEPARATORS).casefold().split()
    return any(token in _TRANSMITTED_TOKENS for token in tokens)


def _channel_kinds(channel_names: list[str], emission_nm: list, nis_colors: list) -> list[str]:
    """``"blank"``, ``"transmitted"`` or ``"fluorescence"`` per channel."""
    blanks = _blank_channel_indices_from_names(channel_names)
    kinds = []
    for index, name in enumerate(channel_names):
        if index in blanks:
            kinds.append("blank")
        elif is_transmitted_light(name, emission_nm[index], nis_colors[index]):
            kinds.append("transmitted")
        else:
            kinds.append("fluorescence")
    return kinds


def _padded(values, count: int) -> list:
    """``values`` as a list of exactly ``count`` entries, padded with None."""
    out = list(values or [])[:count]
    out.extend([None] * (count - len(out)))
    return out


def channel_colormaps(channel_names, emission_nm=None, nis_colors=None) -> list[str]:
    """The colormap of every channel of one file, by channel index.

    Derived from the emission wavelength alone, with no table of dye names. The
    answer depends on the FILE'S whole channel set and on nothing else, so
    loading a subset, loading channels one at a time through Update or ticking
    Black later never changes what a channel is shown in.

    In order: a blank channel (name blank or black, or unnamed) is gray; a
    transmitted-light channel is gray; every fluorescence channel of a
    one-channel file is gray, because a one-channel image is a grayscale image;
    then fluorescence channels with a wavelength are placed in ascending
    wavelength (ties by the NIS colour's hue, then by index) and each takes its
    natural hue if free, otherwise the first free hue of its move list, a
    far-red channel choosing by distance; last, channels with no usable
    wavelength take the fallback hues in index order.
    """
    names = [str(name or "") for name in (channel_names or [])]
    count = len(names)
    emission = [usable_emission(nm) for nm in _padded(emission_nm, count)]
    colors = _padded(nis_colors, count)
    out = ["gray"] * count
    if count <= 1:
        return out
    kinds = _channel_kinds(names, emission, colors)
    fluorescence = [index for index, kind in enumerate(kinds) if kind == "fluorescence"]
    used: set[str] = set()

    def take(index: int, hue: str) -> None:
        out[index] = hue
        if hue != "gray":
            used.add(hue)

    with_wavelength = [index for index in fluorescence if emission[index] is not None]

    def _placement_key(i: int) -> tuple[int, float, float, int]:
        # Within the 546-640 nm visible magenta bin, place in DESCENDING
        # wavelength so the longer red probe (e.g. mCherry) keeps magenta and
        # the shorter orange probe (e.g. Cy3, tdTomato) moves to yellow first.
        nm = emission[i]
        if nm <= 545:
            return (0, nm, _nis_hue_angle(colors[i]), i)
        if nm <= 640:
            return (1, -nm, _nis_hue_angle(colors[i]), i)
        return (2, nm, _nis_hue_angle(colors[i]), i)

    for index in sorted(with_wavelength, key=_placement_key):
        nm = emission[index]
        natural = natural_hue(nm)
        if natural not in used:
            take(index, natural)
        elif nm > 640:
            take(index, _far_red_pick(used))
        else:
            take(index, next((hue for hue in _MOVE_LISTS[natural] if hue not in used), "gray"))
    for index in fluorescence:
        if emission[index] is None:
            take(index, next((hue for hue in _FALLBACK_HUES if hue not in used), "gray"))
    return out


def colour_notes(channel_names, emission_nm=None, nis_colors=None, colormaps=None) -> list[str]:
    """One sentence per channel that is not shown in its natural hue.

    For the state line, which names each such channel once: a biologist who
    sees Cy5 in cyan must be told it moved, and why in one clause.
    """
    names = [str(name or "") for name in (channel_names or [])]
    count = len(names)
    emission = [usable_emission(nm) for nm in _padded(emission_nm, count)]
    colors = _padded(nis_colors, count)
    shown = list(colormaps) if colormaps is not None else channel_colormaps(names, emission, colors)
    if count <= 1:
        return []
    kinds = _channel_kinds(names, emission, colors)
    # The labels the layers carry, so two channels called DAPI are "DAPI [C0]"
    # and "DAPI [C1]" here as well.
    labels = channel_labels(names)
    notes = []
    for index in range(count):
        if kinds[index] != "fluorescence" or emission[index] is None or index >= len(shown):
            continue
        natural = natural_hue(emission[index])
        if shown[index] != natural:
            notes.append(f"{labels[index]} is shown in {shown[index]} because {natural} was taken")
    return notes


def display_defaults(colormaps, channel_index: int, *, base: bool, rgb: bool = False) -> dict[str, str]:
    """What a layer is added with: its blending and, unless it is RGB, its colour.

    ``base`` is whether this layer is the bottom-most of its composite (one
    position of one file). The base paints over whatever lies below it and every
    other layer of the composite adds onto the base, which is napari's own
    ``channel_axis`` rule applied by list position. An RGB layer carries its own
    colour and gets no colormap.
    """
    out = {"blending": BASE_BLENDING if base else STACK_BLENDING}
    if not rgb:
        out["colormap"] = str(colormaps[channel_index]) if 0 <= channel_index < len(colormaps or []) else "gray"
    return out


class LazyUnavailableError(RuntimeError):
    """This file cannot be read lazily, and nobody could be asked what to do instead.

    Public and documented, because a user sees it. Raised in two places for one
    reason: the reader raises it when a lazy construction fails, and the dock
    widget raises it where there is no ``QApplication`` to put a dialog on. An
    eager read of a file the caller asked to load lazily is a decision about
    their machine's memory, and it is not the plugin's to make silently.

    Catch it to fall back to an eager read deliberately::

        from napari_nd2_loader import LazyUnavailableError

        try:
            layers = viewer.open("stack.nd2", plugin="napari-nd2-loader")
        except LazyUnavailableError as exc:
            print("not lazily readable:", exc)
    """


class SourceChangedError(OSError):
    """The file at this path is not the one this load started from.

    Public and documented, because a user sees it. An ND2 read is not one act:
    the metadata is read first, the pixels come later, and a lazy layer reopens
    the path every time it is sliced. Between any two of those the file at that
    path can be replaced by a different acquisition of the same size and shape,
    and the result is old metadata over new pixels, which looks plausible and is
    wrong.

    An ``OSError``, so a caller who already handles unreadable files handles this
    too::

        from napari_nd2_loader import SourceChangedError

        try:
            layers = viewer.open("stack.nd2", plugin="napari-nd2-loader")
        except SourceChangedError as exc:
            print("replaced under us:", exc)
    """


class FileStamp(NamedTuple):
    """What the filesystem said about one file at one moment.

    Four fields, because none of them decides on its own. ``dev`` and ``ino``
    catch a replacement that swapped the directory entry, which is what an atomic
    ``mv`` over the path does. ``size`` catches a truncation or an append that
    reused the inode. ``mtime_ns`` catches an in-place rewrite that kept both.

    Practical change detection, and not proof that the bytes are unchanged. A
    rewrite in place that keeps the inode, the length and the modification time
    to the nanosecond is invisible here, and no cheap check would see it. What it
    catches is the accidental replacement: an acquisition re-run to the same
    name, a file copied over another, a sync client swapping a file in.
    """

    dev: int
    ino: int
    size: int
    mtime_ns: int


def absolute_path(path: str) -> str:
    """``path`` made absolute, with ``~`` expanded and symlinks left alone.

    Deliberately not ``Path.resolve``. Resolving follows symlinks, so opening a
    link would store the file it points at and name every layer after something
    the user never typed. ``abspath`` normalises ``..`` without asking the
    filesystem what anything points at, which is the whole difference.
    """
    return os.path.abspath(os.path.expanduser(path))  # noqa: PTH100, PTH111 - see the docstring


def stamp_file(path: str) -> FileStamp | None:
    """Stamp one file, or None when the filesystem will not say.

    None is "unknown", never "unchanged". Every comparison below treats an
    unknown on either side as a failure, because a baseline that was never taken
    cannot show that nothing moved.
    """
    try:
        info = Path(path).stat()
    except OSError as exc:
        _suppressed(f"stamp '{Path(path).name}' for change detection", exc, expected=True)
        return None
    return FileStamp(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def guard_blocks(array, path: str, baseline: FileStamp | None):
    """Wrap a lazy array so every block it hands back is checked against ``baseline``.

    nd2 turns a stale frame offset into ``np.zeros``: ``modern_reader.py`` catches
    the ``TypeError`` from building an array over a too-short mmap and calls
    ``_missing_frame``, which fabricates a zero-filled frame. So a file truncated
    under a live lazy layer computes to a black image with no exception, through
    ``np.asarray``, through ``arr[i].compute()``, through ``dask.compute`` and
    through napari's own slicing. None of them raise.

    Per block rather than per load, for two reasons. napari's own dask cache can
    serve one correct slice next to a dozen fabricated ones, so a guard that
    sampled a single slice would be told the file was fine by the cache. And the
    read that matters happens inside napari's slicer, long after any check the
    reader could perform on its way out. The cost is one ``stat`` against a chunk
    read of megabytes.

    Still not proof that the bytes are unchanged. Padding a truncated file back to
    its length and restoring its modification time defeats it, and so does
    overwriting frames in place. What it catches is the case a half-written
    acquisition produces.
    """
    if baseline is None:
        # Nothing to compare against. Wrapping would add a syscall per block to
        # answer a question that has no answer for this path.
        return array

    def checked(block):
        check_unchanged(
            path,
            baseline,
            when="these pixels were handed back",
            consequence="they were discarded rather than displayed",
        )
        return block

    try:
        return array.map_blocks(checked, dtype=array.dtype, meta=array._meta)
    except (AttributeError, TypeError) as exc:
        # Not a dask array, so there are no blocks to guard. An eager read is
        # already covered by the check before it materialises.
        _suppressed("guard the lazy blocks of this array against a file change", exc, expected=True)
        return array


def check_unchanged(
    path: str, baseline: FileStamp | None, *, when: str, consequence: str = "nothing was loaded"
) -> None:
    """Refuse to go on if the file at ``path`` is no longer the stamped one.

    Called before every resource acquisition, immediately before any eager
    materialisation, and per block from ``guard_blocks``.

    Two unknowns are not a mismatch. A path the filesystem would not describe
    when the load started and still will not describe now has told us nothing
    either time, and refusing a file that opens perfectly well because ``stat``
    is silent about it would cost the user their file to protect them from
    nothing. This is the one case the check does not cover, and it is stated
    rather than hidden: no change detection is available for such a path.

    One unknown against one known IS a mismatch, in both directions. A path that
    could not be described and now can has had something appear at it, and a path
    that could be described and now cannot has lost what was there.

    Args:
        path: The file this load is built from.
        baseline: What ``stamp_file`` returned when the load started.
        when: What was about to happen, in the past tense, for the message.
        consequence: What the caller did about it. A load says nothing was
            loaded. A block handed back mid-slice says the data was discarded,
            because by then a layer already exists and saying nothing loaded
            would describe the wrong thing. It reaches BOTH message branches
            below, including the one for a file that has vanished.

    Raises:
        SourceChangedError: the two stamps disagree.
    """
    current = stamp_file(path)
    if current == baseline:
        # Equal stamps, or two unknowns. Both mean nothing observable moved.
        return
    name = Path(path).name or path
    if baseline is None or current is None:
        appeared = "appeared at" if baseline is None else "gone from"
        raise SourceChangedError(
            f"'{name}' has {appeared} that path since it was read, so {consequence}. "
            "The metadata this load is built from describes what was there before."
        )
    raise SourceChangedError(
        f"'{name}' changed on disk before {when}, so {consequence}. The metadata this load "
        "is built from describes the earlier file, and pairing it with the current one would "
        "produce an image that looks right and is not. Open the file again to read it as it is now."
    )


class FileFacts(NamedTuple):
    """Everything one ND2 says about itself, read once with the file open.

    The reader and the widget both work from this rather than from a live
    ``ND2File``, so the file is opened once, described, and closed. napari closes
    nothing a reader opens, so holding a handle open past this point would be a
    leak nobody else will clean up.
    """

    path: str
    sizes: dict[str, int]
    axes: list[str]
    dtype: np.dtype
    voxel_um: dict[str, float | None]
    channel_names: list[str]
    position_names: list[str]
    is_rgb: bool
    is_legacy: bool
    dask_chunk: tuple[int, ...] | None
    #: What the file looked like to the filesystem when these facts were read.
    #: Every later acquisition checks against it, so old metadata can never be
    #: paired with a file that was replaced at the same path. None when the
    #: filesystem would not say, which every later check treats as a failure.
    stamp: FileStamp | None = None
    #: Per channel, the emission wavelength in nm as the file wrote it (a
    #: sentinel included) and the NIS-Elements display colour, both None when
    #: the file did not say. What ``channel_colormaps`` works from.
    channel_emission_nm: tuple[float | None, ...] = ()
    channel_colors: tuple[tuple[int, int, int] | None, ...] = ()
    #: Per-channel acquisition metadata (with ``magnification_source`` provenance)
    #: and verbatim per-file Nikon ``text_info``.
    channel_acquisition: tuple[dict[str, Any], ...] = ()
    text_info: dict[str, str] | None = None

    @property
    def layer_axes(self) -> list[str]:
        """Axes that become layer dimensions: the file's own, minus P and C.

        S stays when the file's sample axis cannot be handed to napari as colour,
        because then it is an ordinary dimension. ``rgb_ready`` decides which.
        """
        dropped = {"P", "C", "S"} if rgb_ready(self) else {"P", "C"}
        return [ax for ax in self.axes if ax not in dropped]

    @property
    def array_axes(self) -> list[str]:
        """Axes of one per-layer array: the file's own, minus P and C."""
        return [ax for ax in self.axes if ax not in {"P", "C"}]

    def as_snapshot(self) -> dict[str, Any]:
        """A plain dict for the registry, so the widget can refill without reopening.

        The stamp travels with it. A widget prefilled from a snapshot has read no
        file itself, so without the stamp its next Load would compare a baseline
        it never took against a real one and refuse a file nothing is wrong with.
        """
        return {
            "stamp": self.stamp,
            "path": self.path,
            "sizes": dict(self.sizes),
            "axes": list(self.axes),
            "voxel_um": dict(self.voxel_um),
            "channel_names": list(self.channel_names),
            "position_names": list(self.position_names),
            "dtype": str(self.dtype),
            "is_rgb": self.is_rgb,
            "dask_chunk": self.dask_chunk,
            "channel_emission_nm": list(self.channel_emission_nm),
            "channel_colors": [None if color is None else list(color) for color in self.channel_colors],
            "channel_acquisition": [
                {**entry, "modality": list(entry.get("modality") or [])} for entry in self.channel_acquisition
            ],
            "text_info": dict(self.text_info or {}),
        }


def rgb_ready(facts: FileFacts) -> bool:
    """Whether this file's sample axis can be handed to napari as colour.

    Three conditions, all needed. nd2's ``is_rgb`` is true at 3 or 4 components
    per channel but only
    puts an ``S`` axis in ``sizes`` at 3, folding four into ``C`` instead, so
    ``is_rgb`` alone would claim an axis that is not there. ``S`` must be the
    trailing axis, because that is what ``rgb=True`` means to napari. And napari
    raises unless that axis is 3 or 4 long.
    """
    return bool(facts.is_rgb) and bool(facts.axes) and facts.axes[-1] == "S" and int(facts.sizes.get("S", 0)) in (3, 4)


def read_file_facts(path: str) -> FileFacts:
    """Open one ND2, describe it, and close it.

    The dask chunking is read here too, because it costs nothing while the file
    is open and the strategy needs it. Building the graph decodes no frame, so
    this is safe even for a legacy file with no decoder installed.

    The file is stamped before the open and checked again after the close. Both,
    because a file can be replaced during the read itself: stamping only once
    would describe a file that was already gone by the time the description was
    finished.

    Raises:
        SourceChangedError: the file was replaced while it was being described.
    """
    baseline = stamp_file(path)
    with nd2.ND2File(path) as handle:
        sizes = {str(k): int(v) for k, v in handle.sizes.items()}
        axes = list(sizes.keys())
        metadata = handle.metadata
        experiment = _safe_experiment(handle)
        text_info = _safe_text_info(handle)
        voxel_um = _safe_voxel_sizes_um(handle)
        dtype = _dtype_from_attributes(handle.attributes)
        is_rgb = bool(getattr(handle, "is_rgb", False))
        is_legacy = bool(getattr(handle, "is_legacy", False))
        c_count = int(sizes.get("C", 1))
        channel_acquisition = tuple(_safe_channel_acquisition(metadata, c_count, handle=handle))
        try:
            dask_chunk = tuple(int(c) for c in handle.to_dask(**LAZY_KWARGS).chunksize)
        except Exception as exc:
            dask_chunk = None
            _suppressed("read the file's dask chunking", exc, expected=True)

    check_unchanged(path, baseline, when="the file could be described")

    p_count = int(sizes.get("P", 1))
    emission, colors = _safe_channel_spectra(metadata, c_count)
    return FileFacts(
        path=path,
        sizes=sizes,
        axes=axes,
        dtype=dtype,
        voxel_um=voxel_um,
        channel_names=_safe_channel_names(metadata, c_count),
        position_names=_safe_position_names(metadata, p_count, experiment=experiment),
        is_rgb=is_rgb,
        is_legacy=is_legacy,
        dask_chunk=dask_chunk,
        stamp=baseline,
        channel_emission_nm=tuple(emission),
        channel_colors=tuple(colors),
        channel_acquisition=channel_acquisition,
        text_info=text_info,
    )


def cull_graph(array):
    """One layer's array carrying only the tasks that layer needs.

    ``np.take`` on a dask array narrows the SHAPE and keeps the GRAPH. Every
    per-layer array a split produces therefore carries the whole file's task
    graph, and napari walks that graph when the layer is inserted, so the cost of
    adding one layer scales with the size of the whole file rather than with the
    layer.

    ``dask.optimization.cull`` drops only tasks no output key can reach, so this
    changes nothing about what the array computes: the pixels are identical and
    the per-block change guard still runs.

    Anything that is not a dask array is returned unchanged.
    """
    graph = getattr(array, "dask", None)
    if graph is None or not hasattr(array, "__dask_keys__"):
        return array
    try:
        import dask.array as _da
        from dask.core import flatten
        from dask.optimization import cull

        keys = list(flatten(array.__dask_keys__()))
        culled, _dependencies = cull(dict(graph), keys)
        return _da.Array(culled, array.name, array.chunks, meta=array._meta)
    except Exception as exc:
        # A graph that will not cull costs a slower layer, never a wrong one.
        _suppressed("cull one layer's task graph, so inserting it stays slow", exc, expected=True)
        return array


def split_positions_channels(data, axes: list[str]) -> tuple[dict[int, list], list[str]]:
    """Split an array into per-position lists of single-channel arrays.

    P and C are indexed by name rather than by offset, because ND2's canonical
    order interleaves C between Z and Y and a fixed offset slices the wrong axis.
    Returns the remaining axis order too, which is the per-layer array's own and
    is what downstream zoom factors align to. It still contains ``S`` when the
    file has one, because that axis is part of the array.

    Each array is culled, because a slice of a dask array keeps the whole graph
    and every consumer here hands its result straight to napari.
    """
    arrays: dict[int, list] = {}
    if "P" in axes:
        p_idx = axes.index("P")
        pos_axes = axes[:p_idx] + axes[p_idx + 1 :]
        for pos in range(data.shape[p_idx]):
            arrays[pos] = _split_channels(np.take(data, pos, axis=p_idx), pos_axes)
        return arrays, [ax for ax in pos_axes if ax != "C"]

    arrays[0] = _split_channels(data, axes)
    return arrays, [ax for ax in axes if ax not in {"P", "C"}]


def _split_channels(data, axes: list[str]) -> list:
    if "C" not in axes:
        return [cull_graph(data)]
    c_idx = axes.index("C")
    return [cull_graph(np.take(data, c, axis=c_idx)) for c in range(data.shape[c_idx])]


def resolve_strategy(facts: FileFacts, *, positions: int, channels: int, free_bytes: int | None = None) -> Strategy:
    """Auto's answer for a selection, with no widget and no Qt.

    The same rule the dock widget applies, so a drag and drop and a Load of the
    same selection agree about memory. Size decides first, because running out of
    it is the failure that cannot be undone. A time axis is an additional reason
    and not the rule.

    Uncertain means lazy, and free memory that cannot be read means lazy: Auto
    exists to answer "does an eager load fit", and with no reading of free memory
    that question has no answer, so the choice that cannot exhaust an unknown
    machine is the one to make.
    """
    free = available_ram_bytes() if free_bytes is None else free_bytes
    layer_shape = tuple(facts.sizes[ax] for ax in facts.array_axes)
    per_layer = estimate_nbytes(layer_shape, facts.dtype)
    eager = per_layer * max(0, positions) * max(0, channels)
    layers = max(0, positions) * max(0, channels)

    plane, stack, insert = lazy_costs(
        facts.sizes,
        facts.axes,
        facts.dtype,
        facts.dask_chunk,
        positions=positions,
        channels=channels,
    )

    def made(mode: str, reason: str) -> Strategy:
        return Strategy(mode, reason, eager, free, plane, stack, layers, insert_bytes=insert)

    if free is None:
        return made("lazy", "Virtual stack, because free memory could not be read.")
    if eager > 0.5 * free:
        return made("lazy", f"Virtual stack. Loading into memory would need {format_bytes(eager)}.")
    if "T" in facts.axes and int(facts.sizes.get("T", 1)) > 1:
        return made("lazy", "Virtual stack, because this is a time series.")
    return made("eager", f"Load into memory: {format_bytes(eager)}.")


def lazy_costs(
    sizes: dict[str, int],
    axes: list[str],
    dtype,
    dask_chunk: tuple[int, ...] | None,
    *,
    positions: int = 1,
    channels: int = 1,
) -> tuple[int, int, int]:
    """What a lazy load reads: per displayed plane, per 3D stack, and to insert.

    The plane figure is what one BLOCK READ costs, and it is not divided by the
    layer count. nd2 chunks a whole FRAME and a frame spans every channel, so the
    per-channel split, which is ``np.take`` over the same graph, still reads the
    whole frame off disk for one channel's plane.

    The insert figure has two halves and they scale differently.

    The BLOCKS a press reads scale with POSITIONS and not with channels: every
    per-channel layer of one position sits on the same chunk keys, so eight
    layers of an eight-channel file read the same blocks one layer would, while a
    second POSITION is a different index into the chunk grid and reads its own.
    There are two reads per position where a slider can move and one where none
    can: napari takes a slice at the origin when the layer is built and another
    once the dimension sliders snap to the middle. Initial contrast limits are
    pre-sampled from 1-3 discarded frames before insertion and do not stay in
    napari's cache.

    What each LAYER KEEPS of those blocks is the second half, and it does scale
    with channels. Each read materialises that layer's own single-channel plane
    through ``np.take`` and dask's finalize keeps a second one, and both land in
    napari's dask cache and stay there, so the extra channels are not served free.

    An underestimate by a constant while napari's cache is still growing, and an
    overestimate once it is full: the cache is capped at a quarter of total RAM,
    and past that point blocks are evicted rather than retained. Allocator slack
    is not modelled.

    Returns:
        ``(plane_bytes, stack_bytes, insert_bytes)``.
    """
    itemsize = int(np.dtype(dtype).itemsize)
    layer_axes = [ax for ax in axes if ax not in {"P", "C"}]

    plane = 0
    if dask_chunk is not None and len(dask_chunk) == len(axes):
        # The whole chunk, every axis of it. This is what one block read costs.
        plane = math.prod(int(size) for size in dask_chunk) * itemsize
    if not plane:
        # No chunking to read. A frame is the honest fallback, and a frame
        # includes the channels.
        frame = [int(sizes[ax]) for ax in axes if ax in {"C", "Y", "X", "S"}]
        plane = math.prod(frame) * itemsize if frame else 0

    stack = 0
    if "Z" in sizes:
        volume = [int(sizes[ax]) for ax in layer_axes if ax in {"Z", "Y", "X", "S"}]
        stack = math.prod(volume) * itemsize if volume else 0

    # Two slices where there is a slider that can MOVE, one where there is not.
    # napari snaps a new layer's sliders to the middle, and for an axis of length
    # 1 or 2 the middle is index 0, which is where the first read already was, so
    # the second request is the same block and is served from cache. Testing for
    # the presence of the axis instead overstates a Z=2 file by exactly two.
    sliders = [ax for ax in layer_axes if ax not in {"Y", "X", "S"} and int(sizes.get(ax, 1)) > 2]
    reads = 2 if sliders else 1
    # What the READS cost, per position. This half is flat in channels: the same
    # frame indices are read at every channel count, and only positions add more.
    per_position = plane * reads
    # What each LAYER KEEPS of those blocks, which is not flat in channels. Every
    # per-channel layer is `np.take` of the shared block, so each read
    # materialises that layer's own single-channel plane and dask's finalize
    # keeps a second one. Both land in napari's dask cache and stay there.
    in_file = int(sizes.get("C", 1)) or 1
    if dask_chunk is not None and len(dask_chunk) == len(axes) and "C" in axes:
        in_file = int(dask_chunk[axes.index("C")]) or in_file
    # Two copies per read where the block spans several channels, because the
    # take copies and the finalize copies again. One where the block is already
    # the layer's own plane, because then there is no take.
    per_layer = (2 if in_file > 1 else 1) * (plane // in_file) * reads
    # Nothing ticked reads nothing. Quoting a figure for a load that produces no
    # layers is the same defect as quoting the wrong one.
    wanted = max(0, positions) if max(0, channels) else 0
    insert = wanted * (per_position + max(0, channels) * per_layer)
    return plane, stack, insert


def update_peak(
    sizes: dict[str, int],
    axes: list[str],
    dtype,
    dask_chunk: tuple[int, ...] | None,
    *,
    prepared: int = 0,
    prepared_positions: int = 0,
    resident_eager: int = 0,
    lazy_wanted: bool = False,
    output_shape: tuple[int, ...] | None = None,
    resident_bytes: int | None = None,
    prefilter: bool = False,
) -> tuple[int, int, int] | None:
    """A COMPUTED ESTIMATE of what an Update holds at once. It measures nothing.

    An estimate and not a bound, in either direction. It is shape arithmetic, and
    it reads over on a Cubic downsample, where the spline filter is charged on
    top of the compute rather than on top of the interpolation it runs during.
    Nothing on screen may call it a floor.

    ``output_shape`` is the shape the layers will actually have. Using the FILE's
    per-layer shape for something the panel is about to interpolate understates
    an update by the whole resample factor.

    The eager transient has two shapes, because the build has two moments.
    Computing one layer holds TWO source arrays: dask holds the blocks it has
    computed and the concatenation of them at the same time. Interpolating one
    layer holds its source and its output. Layers are built one at a time, so the
    peak is whichever of those is larger with the layers already built beside it:

        max(built * (prepared - 1) + 2 * source,  built * prepared + source)

    The first term wins when the outputs are smaller than the source, which is a
    downsample, and the second when they are larger. Counting one source per
    layer loses a whole source array at one layer.

    ``prefilter`` is the third term. scipy's zoom above order 1 runs a spline
    filter first, and that allocates a FLOAT64 copy of the array it is given
    whatever the input dtype, which on a uint16 file is four times the source,
    per build, and the Interpolation combo offers it in two clicks.

    What it does not model: allocator slack, dask's own scheduling overhead, and
    the texture a real napari canvas uploads. So it is compared against a
    FRACTION of free memory rather than against all of it. See
    ``_confirm_update_peak``.

    Prepare-first is why there is a peak at all: Update reads, computes,
    resamples and scales while every layer already there still holds its own
    data, so the two exist at once. Removal is last on purpose, because a removal
    that happens first cannot be taken back, so the layers being removed are
    resident throughout and are counted.

    Args:
        sizes: the file's own axis sizes.
        axes: the file's own axis order.
        dtype: the file's dtype.
        dask_chunk: the file's real dask chunking, for the lazy case.
        prepared: how many layers Update will build before touching the viewer,
            which is everything it adds plus everything whose data it replaces.
        prepared_positions: how many DISTINCT positions those layers span. A lazy
            insertion reads per position and not per layer, the same as a load.
        resident_eager: how many layers of this group are in the viewer now with
            their pixels in memory. A lazy layer holds a graph and is counted at
            zero, which is what it costs.
        lazy_wanted: whether the prepared layers will be lazy.
        output_shape: the per-layer shape AFTER any resample, when the caller
            knows it. The file's own per-layer shape when it does not.
        resident_bytes: what the resident layers actually hold, when the caller
            can read it off them. Computed from the file's shape when it cannot,
            which is wrong by exactly the resample they were built with.
        prefilter: whether a spline filter above order 1 will run, which
            allocates a float64 copy of what it is given whatever the dtype.

    Returns:
        ``(prepare_bytes, resident_bytes, peak_bytes)``, or None when the axes and
        the sizes do not describe a shape. No caller reaches that, because the
        widget builds its axes from the keys of its sizes, and it is refused
        rather than answered with a product over the axes that happen to be there.
    """
    itemsize = int(np.dtype(dtype).itemsize)
    layer_axes = [ax for ax in axes if ax not in {"P", "C"}]
    if not layer_axes or any(ax not in sizes for ax in layer_axes):
        # A shape nobody can compute has no answer. Dropping the missing axis out
        # of the product would understate by exactly that axis, silently, and the
        # caller reads a small number as a small update.
        return None
    source_shape = tuple(int(sizes[ax]) for ax in layer_axes)
    source_per_layer = math.prod(source_shape) * itemsize if source_shape else 0
    built_per_layer = math.prod(int(size) for size in output_shape) * itemsize if output_shape else source_per_layer

    prepared = max(0, int(prepared))
    if lazy_wanted:
        # A lazy layer is a graph until napari inserts it, and the read happens
        # AT insertion, which is before the removal phase. So it overlaps the
        # resident layers exactly as an eager prepare does.
        #
        # The channel count is the one this press really builds. Charging for one
        # channel understates an update adding seven at a position by the channel
        # count, on a cold cache. On a warm cache the blocks are already held and
        # this overcharges, which is a dialog nobody needed rather than a gate
        # that missed a press which does not fit.
        positions_now = max(0, int(prepared_positions))
        channels_now = -(-prepared // positions_now) if positions_now else 0
        _plane, _stack, prepare = lazy_costs(
            sizes,
            axes,
            dtype,
            dask_chunk,
            positions=positions_now,
            channels=channels_now,
        )
    else:
        # Whichever moment of the build holds more: the compute of the last
        # layer, which holds two sources beside the ones already built, or its
        # interpolation, which holds one source beside all of them.
        computing = built_per_layer * max(0, prepared - 1) + 2 * source_per_layer
        interpolating = built_per_layer * prepared + source_per_layer
        prepare = max(computing, interpolating) if prepared else 0
        if prefilter and prepared:
            # A spline filter above order 1 makes a float64 copy of what it is
            # given, whatever the dtype it was given.
            prepare += math.prod(source_shape) * 8

    resident = source_per_layer * max(0, int(resident_eager)) if resident_bytes is None else max(0, int(resident_bytes))
    return prepare, resident, prepare + resident


def format_bytes(num_bytes: int) -> str:
    """GB with one decimal, MB below that, KB below that (binary 1024 steps).

    Uses MB/GB labels to match Fiji, macOS and Windows. The KB tier is there so
    a small file does not render as "0 MB".
    """
    if num_bytes >= 1024**3:
        return f"{num_bytes / 1024**3:.1f} GB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / 1024**2:.0f} MB"
    return f"{num_bytes / 1024:.0f} KB"
