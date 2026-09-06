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
import math
import logging
import importlib.util
from typing import Any, NamedTuple
from pathlib import Path
from collections import Counter

import nd2
import numpy as np

from ._utils import estimate_nbytes, available_ram_bytes

#: Named for the package, so a user can silence or raise it like any other.
logger = logging.getLogger("napari_nd2")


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
        "napari-nd2 could not %s: %s: %s",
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
    'Install it with: pip install "napari-nd2[legacy]"'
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


def _safe_position_names(metadata, p_count: int) -> list[str]:
    names: list[str] = []
    try:
        meta = metadata
        positions = getattr(meta, "fields_of_view", None)
        if positions is None:
            positions = getattr(meta, "positions", None)
        if positions:
            for i, pos in enumerate(positions):
                name = getattr(pos, "name", None)
                if not name:
                    name = getattr(pos, "label", None)
                names.append(str(name) if name else f"pos{i}")
    except Exception as exc:
        _suppressed("read the names the file records", exc, expected=True)
        names = []

    if len(names) < p_count:
        names.extend([f"pos{i}" for i in range(len(names), p_count)])
    return names[:p_count]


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


class LazyUnavailableError(RuntimeError):
    """This file cannot be read lazily, and nobody could be asked what to do instead.

    Public and documented, because a user sees it. Raised in two places for one
    reason: the reader raises it when a lazy construction fails, and the dock
    widget raises it where there is no ``QApplication`` to put a dialog on. An
    eager read of a file the caller asked to load lazily is a decision about
    their machine's memory, and it is not the plugin's to make silently.

    Catch it to fall back to an eager read deliberately::

        from napari_nd2 import LazyUnavailableError

        try:
            layers = viewer.open("stack.nd2", plugin="napari-nd2")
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

        from napari_nd2 import SourceChangedError

        try:
            layers = viewer.open("stack.nd2", plugin="napari-nd2")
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
        voxel_um = _safe_voxel_sizes_um(handle)
        dtype = _dtype_from_attributes(handle.attributes)
        is_rgb = bool(getattr(handle, "is_rgb", False))
        is_legacy = bool(getattr(handle, "is_legacy", False))
        try:
            dask_chunk = tuple(int(c) for c in handle.to_dask(**LAZY_KWARGS).chunksize)
        except Exception as exc:
            dask_chunk = None
            _suppressed("read the file's dask chunking", exc, expected=True)

    check_unchanged(path, baseline, when="the file could be described")

    c_count = int(sizes.get("C", 1))
    p_count = int(sizes.get("P", 1))
    return FileFacts(
        path=path,
        sizes=sizes,
        axes=axes,
        dtype=dtype,
        voxel_um=voxel_um,
        channel_names=_safe_channel_names(metadata, c_count),
        position_names=_safe_position_names(metadata, p_count),
        is_rgb=is_rgb,
        is_legacy=is_legacy,
        dask_chunk=dask_chunk,
        stamp=baseline,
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
        return made("lazy", "Lazy (Dask), because free memory could not be read.")
    if eager > 0.5 * free:
        return made("lazy", f"Lazy (Dask). An eager read would need {eager / 1024**3:.2f} GiB.")
    if "T" in facts.axes and int(facts.sizes.get("T", 1)) > 1:
        return made("lazy", "Lazy (Dask), because of the time axis.")
    return made("eager", f"Eager: {eager / 1024**3:.2f} GiB into memory.")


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
    once the dimension sliders snap to the middle. The contrast limits reuse the
    plane already materialised and read nothing.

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
    """GiB with one decimal, MiB below that, KiB below that.

    Powers of 1024, and named as such. The KiB tier is there so a small file does
    not render as "0 MiB".
    """
    if num_bytes >= 1024**3:
        return f"{num_bytes / 1024**3:.1f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / 1024**2:.0f} MiB"
    return f"{num_bytes / 1024:.0f} KiB"
