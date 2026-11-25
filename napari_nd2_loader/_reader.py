"""napari reader for ND2 files.

Returns real layers. Drag an ND2 onto the viewer, or open it from a script, and
the pixels arrive:

    import napari
    viewer = napari.Viewer()
    layers = viewer.open("stack.nd2", plugin="napari-nd2-loader")

Note the explicit plugin. ``ViewerModel.open`` declares ``plugin='napari'`` as
its default on napari 0.7.0, and that raises ValueError before any plugin is
consulted, so the form napari's own documentation uses does not reach any reader
at all. ``plugin=None`` lets napari choose, and the GUI passes exactly that.

What one file becomes, and this is the default rather than a setting:

* the first source position, P index 0, when the file has several
* every channel, each its own scalar image layer
* every T, Z and any other preserved experiment axis, in full
* pixel coordinates

The dock widget is where a different selection is made. It is the place to
choose positions, resample, or switch to microns, and it opens prefilled after a
drop so the choice is one click away rather than a second file open.

Anything richer than "load the obvious thing" is deliberately not here. A reader
runs with no viewer, no dialog and no event loop, so it cannot ask a question,
and guessing at the answer is worse than loading the default and letting the
widget offer the rest.
"""

from __future__ import annotations

import os
import weakref
from typing import Any, NamedTuple
from pathlib import Path
from contextvars import ContextVar
from collections.abc import Callable, Sequence

import numpy as np

from ._core import (
    LAZY_KWARGS,
    _ALL_BLANK_LOADS_EVERY_CHANNEL,
    FileFacts,
    SourceChangedError,
    LazyUnavailableError,
    logger,
    rgb_ready,
    _suppressed,
    guard_blocks,
    _scaled_voxel,
    absolute_path,
    channel_labels,
    check_unchanged,
    read_file_facts,
    display_defaults,
    resolve_strategy,
    channel_colormaps,
    raw_position_name,
    _describe_file_error,
    sampled_contrast_limits,
    split_positions_channels,
    layer_acquisition_metadata,
    sampled_position_contrast_limits,
    _blank_channel_indices_from_names,
)
from ._registry import METADATA_KEY, LayerRecord, new_load_id

LayerData = tuple[Any, dict, str]
PathLike = str | os.PathLike
PathOrPaths = PathLike | list[PathLike]

#: Suffixes this reader claims, compared case-insensitively. The manifest's own
#: glob is matched by npe2 first, and npe2 is already case-insensitive about it,
#: but a direct caller reaches get_reader without that filter.
_SUFFIXES = (".nd2",)


def _as_path(candidate: Any) -> str | None:
    """A filesystem path as a string, or None if this is not one.

    ``os.PathLike`` as well as ``str``. napari and npe2 both call ``os.fspath``
    before a reader sees the value, but napari's own ``PathLike`` includes
    ``Path``, and a caller using the documented type reaches this directly.
    """
    if isinstance(candidate, os.PathLike):
        candidate = os.fspath(candidate)
    return candidate if isinstance(candidate, str) else None


def _is_nd2(candidate: Any) -> bool:
    """Whether one path looks like an ND2, whatever case the suffix is written in."""
    text = _as_path(candidate)
    return bool(text) and text.lower().endswith(_SUFFIXES)


def get_reader(path: PathOrPaths) -> Callable[[PathOrPaths], list[LayerData]] | None:
    """Return a reader for ``path``, or None to let another plugin answer.

    A list is claimed only when EVERY entry is an ND2. Claiming on the first
    entry alone is order-dependent: a drop of one ND2 and one TIFF would be
    claimed or declined by whichever was dropped first, and when claimed the TIFF
    would be discarded.

    This is the probe phase, so it stays cheap: it opens no file and imports
    nothing beyond what is already loaded.

    Where there is a GUI, the viewer this read is landing in is captured here and
    the callable returned is a closure around it. That is the only moment at which
    the answer is knowable: by the time layers are being inserted, several viewers
    may have moved. A probe that is never called leaves nothing behind, because
    the closure holds the viewer weakly and opens no ticket until it runs.
    """
    candidates = path if isinstance(path, list) else [path]
    if not candidates or not all(_is_nd2(entry) for entry in candidates):
        return None
    viewer = _capture_viewer()
    return reader_function if viewer is None else _reader_bound_to(viewer)


def reader_function(path: PathOrPaths) -> list[LayerData]:
    """Read one ND2 into layers, or say why it cannot.

    How napari asks for the two things:

    * an ordinary drop or File -> Open (``stack=False``) calls this ONCE PER
      FILE with a ``str``. Each file becomes its own group of layers and nothing
      is overwritten.
    * a stacking request (``stack=True``, which the GUI produces with shift held)
      calls this ONCE with the whole LIST. napari is asking for the files
      combined into one dataset, and that is the request refused below.

    So a list of MORE THAN ONE path is the stacking request. napari passes no
    ``stack`` argument to a reader, so there is nothing else to read it from. A
    list of exactly one path is not a stacking request and is read normally,
    because napari and other callers both wrap a single path that way.

    Args:
        path: One ND2 path, or the list napari passes for a shift-drop.

    Returns:
        One LayerData tuple per channel of the first source position.

    Raises:
        ValueError: a stacking request, which this reader does not implement.
        LazyUnavailableError: the file cannot be read lazily, and an eager read is
            not a decision this makes on the caller's behalf.
        SourceChangedError: the file at this path was replaced part-way through
            the read, so the metadata and the pixels come from different files.
        OSError: the file cannot be read at all.
    """
    paths = list(path) if isinstance(path, list) else [path]
    if len(paths) > 1:
        # Refused rather than answered with something else. Reading each file and
        # returning all their layers is easy and is NOT stacking: napari asked
        # for one combined layer and would get several separate ones. A real
        # stack would also have to say what to do when two ND2s disagree about
        # channels, axes or calibration, and there is no default answer to that.
        names = ", ".join(Path(str(p)).name for p in paths[:3])
        more = f" and {len(paths) - 3} more" if len(paths) > 3 else ""
        # No mention of Shift. A programmatic caller can pass a list too, and
        # telling them to let go of a key they never pressed is not an
        # instruction they can act on.
        raise ValueError(
            f"napari-nd2-loader does not combine several ND2 files into one dataset "
            f"({len(paths)} given: {names}{more}). Open them separately and each becomes "
            "its own set of layers."
        )

    target = _as_path(paths[0]) if paths else None
    if not target:
        raise ValueError(f"napari-nd2-loader cannot read {paths[0]!r}: it is not a filesystem path.")
    return _read_one(target)


def _read_one(target: str) -> list[LayerData]:
    """One file, one load group.

    The path is made absolute first, so the record on every layer still names the
    file after someone changes the working directory. Absolute and not resolved:
    ``resolve`` follows symlinks, and a user who opened a link meant the link.
    The layer names come from it, so resolving would name them after a file the
    user never typed.
    """
    target = absolute_path(target)
    try:
        facts = read_file_facts(target)
    except SourceChangedError:
        # Already phrased in terms of the file and already an OSError. Wrapping it
        # would bury the one sentence that says what actually happened under
        # "could not be read as an ND2 file", which is not what went wrong.
        raise
    except Exception as exc:
        raise OSError(_describe_file_error(target, exc)) from exc

    # WHICH CHANNELS ARE LOADED IS SETTLED BEFORE THE STRATEGY IS RESOLVED. The
    # escape branch below puts every channel back for an all-blank file, so
    # resolving first would size the memory decision for one channel and then
    # read all of them, which is a MemoryError rather than a lazy fallback.
    #
    # The blank-looking channels are not loaded. That is the same class of
    # default as taking the first of ten positions: a choice about what to put on
    # screen without being asked, undone with one click, and never a claim that
    # the rest of the file is not there. The panel lists every channel the file
    # has with the loaded ones ticked, so All followed by Update loads the rest.
    all_channels = max(1, int(facts.sizes.get("C", 1)))
    # Restricted to the channels the file declares, BEFORE anything counts them.
    # `channel_names` and `sizes["C"]` are two different sources and the test
    # below is a count, so a name list longer than the C size would let the count
    # reach the size without every channel being blank. `_safe_channel_names`
    # pads and truncates, which is an invariant one module away.
    blanks = {index for index in _blank_channel_indices_from_names(list(facts.channel_names)) if index < all_channels}
    if len(blanks) >= all_channels and _ALL_BLANK_LOADS_EVERY_CHANNEL:
        # Every channel reads as blank, so the name rule has nothing useful to
        # say about this file and applying it would load nothing at all. The
        # flag is where that exception is decided, for the panel as well.
        blanks = set()

    # Resolved for what will actually be loaded, which is now known.
    wanted_preview = [index for index in range(all_channels) if index not in blanks]
    strategy = resolve_strategy(facts, positions=1, channels=max(1, len(wanted_preview)))
    contrast_by_channel: dict[int, tuple[float, float] | None] = {}
    arrays = _arrays_for_first_position(
        target,
        facts,
        lazy=strategy.mode == "lazy",
        channels=wanted_preview,
        contrast_out=contrast_by_channel,
    )

    load_id = new_load_id()
    wanted = [index for index in range(len(arrays)) if index not in blanks and arrays[index] is not None]
    if not wanted:
        # Reached when the array count and `sizes["C"]` disagree: three channels
        # declared, two arrays returned, both named Blank. No real nd2 does that,
        # because both numbers come from the same handle, and loading nothing is
        # never the answer. It cannot rescue an empty `arrays`, where `_validate`
        # raises "contains no readable image data" instead.
        if any(entry is None for entry in arrays) or (strategy.mode == "lazy" and not contrast_by_channel):
            contrast_by_channel.clear()
            arrays = _arrays_for_first_position(
                target,
                facts,
                lazy=strategy.mode == "lazy",
                channels=None,
                contrast_out=contrast_by_channel,
            )
        wanted = [index for index in range(len(arrays)) if arrays[index] is not None]
        blanks = set()
    # Colours from the file's WHOLE channel set, so a channel is shown the same
    # whether it arrived by drop, Load or Update. The base of the composite is
    # the layer that lands at the bottom: napari appends these in order, so that
    # is the first one, and the reversal at the seal re-derives it.
    colormaps = channel_colormaps(facts.channel_names, facts.channel_emission_nm, facts.channel_colors)
    tuples: list[LayerData] = []
    for channel_index in wanted:
        shown = display_defaults(colormaps, channel_index, base=channel_index == wanted[0], rgb=rgb_ready(facts))
        if channel_index in contrast_by_channel:
            contrast = contrast_by_channel[channel_index]
        else:
            contrast = sampled_contrast_limits(arrays[channel_index], facts.array_axes, rgb=rgb_ready(facts))
        tuples.append(
            _layer_tuple(facts, arrays[channel_index], channel_index, load_id, shown=shown, contrast_limits=contrast)
        )
    if blanks:
        skipped = ", ".join(
            f"C{index} '{facts.channel_names[index]}'"
            if str(facts.channel_names[index]).strip()
            else f"C{index}, unnamed"
            for index in sorted(blanks)
        )
        logger.info(
            "napari-nd2-loader loaded %d of %d channels of %s. The default left out %s, whose whole name is "
            "blank or black compared without case, or which the file did not name. It reads names "
            "and never pixels. Tick them in the ND2 Loader panel and press Update to load them.",
            len(wanted),
            len(arrays),
            Path(target).name,
            skipped,
        )

    _validate(tuples, facts)
    sink = _collector.get()
    if sink is not None:
        # Only when somebody asked. Nothing is recorded on a headless read,
        # because nothing headless would ever come back for it.
        sink.append(
            ReadResult(
                load_id=load_id,
                path=target,
                # Which channels were loaded travels with the snapshot, so the
                # panel ticks exactly those and the first Update after a drop
                # finds no difference.
                snapshot={
                    **facts.as_snapshot(),
                    "loaded_channels": list(wanted),
                    "skipped_channels": sorted(blanks),
                    "strategy": strategy.mode,
                },
                data_objects=[entry[0] for entry in tuples],
            )
        )
    logger.debug("napari-nd2-loader read %s as %d layer(s), %s", target, len(tuples), strategy.mode)
    return tuples


def _materialize_channels(p0, p0_axes: list[str], selected: list[int]) -> dict[int, np.ndarray]:
    """Compute ONLY the selected channels of P=0 into pre-allocated arrays.

    Streams one dask block at a time synchronously with the file handle already
    closed, so each ND2 frame of P=0 is decoded once (never once per channel),
    unwanted channels are discarded per frame, and macOS/Linux mmap pages do
    not accumulate in process RSS. Peak memory stays close to the final output
    arrays alone.
    """
    import dask.array as da

    c_axis = p0_axes.index("C") if "C" in p0_axes else None
    if not isinstance(p0, da.Array):
        if c_axis is None:
            return {0: np.ascontiguousarray(np.asarray(p0))}
        return {c: np.ascontiguousarray(np.asarray(p0[(slice(None),) * c_axis + (c,)])) for c in selected}

    layer_shape = tuple(int(p0.shape[i]) for i in range(p0.ndim) if i != c_axis)
    targets = selected if c_axis is not None else [0]
    outputs = {c: np.empty(layer_shape, dtype=p0.dtype) for c in targets}

    axis_slices: list[list[tuple[int, int]]] = []
    for dim_chunks in p0.chunks:
        pos = 0
        spans: list[tuple[int, int]] = []
        for size in dim_chunks:
            spans.append((pos, pos + int(size)))
            pos += int(size)
        axis_slices.append(spans)

    for block_idx in np.ndindex(*p0.numblocks):
        if c_axis is not None:
            c_start, c_stop = axis_slices[c_axis][block_idx[c_axis]]
            hits = [c for c in targets if c_start <= c < c_stop]
            if not hits:
                continue
        block = np.asarray(p0.blocks[block_idx].compute(scheduler="synchronous"))
        dst_slice = tuple(slice(*axis_slices[i][block_idx[i]]) for i in range(p0.ndim) if i != c_axis)
        if c_axis is None:
            outputs[0][dst_slice] = block
        else:
            for c in hits:
                src_slice = (slice(None),) * c_axis + (c - c_start,)
                outputs[c][dst_slice] = block[src_slice]
        del block

    return outputs


def _arrays_for_first_position(
    target: str,
    facts: FileFacts,
    *,
    lazy: bool,
    channels: Sequence[int] | None = None,
    contrast_out: dict[int, tuple[float, float] | None] | None = None,
) -> list:
    """The per-channel arrays of P index 0 (only ``channels`` materialised when eager).

    Both lazy and eager paths open through ``to_dask(**LAZY_KWARGS)`` rather
    than ``handle.asarray()``, so a multi-position file never reads positions
    beyond P=0 and never allocates unselected or blank channels. If ``to_dask``
    cannot open the file, this refuses with ``LazyUnavailableError`` instead of
    falling back to a whole-file read: the reader has no viewer dialog to ask
    about memory, and the ND2 Loader panel can.

    The file is opened under a context manager and closed on every path before
    any eager block is materialised, so leaked handles never block Windows and
    mmap pages from one frame are released before the next frame is read.

    Checked against the stamp before opening, before acquiring the dask graph,
    after closing, per block via ``guard_blocks``, and after eager streaming.

    Raises:
        SourceChangedError: the file was replaced since it was described.
        LazyUnavailableError: the file cannot be opened via ``to_dask``.
    """
    import nd2

    check_unchanged(target, facts.stamp, when="the pixels were read")
    try:
        with nd2.ND2File(target) as handle:
            if not lazy:
                check_unchanged(target, facts.stamp, when="the pixels were read into memory")
            try:
                raw = handle.to_dask(**LAZY_KWARGS)
                source = guard_blocks(raw, target, facts.stamp)
            except SourceChangedError:
                raise
            except Exception as exc:
                raise LazyUnavailableError(
                    f"'{Path(target).name}' could not be opened as a virtual stack: {exc}. "
                    "Reading it into memory would load the whole file, which this plugin does not "
                    "decide for you. Open it through the ND2 Loader panel to choose."
                ) from exc
        check_unchanged(target, facts.stamp, when="the file was closed again")
    except (SourceChangedError, LazyUnavailableError):
        raise
    except Exception as exc:
        raise OSError(_describe_file_error(target, exc)) from exc

    axes = list(facts.axes)
    if "P" in axes:
        p_idx = axes.index("P")
        if source.shape[p_idx] == 0:
            return []
        p0 = source[(slice(None),) * p_idx + (0,)]
        p0_axes = axes[:p_idx] + axes[p_idx + 1 :]
    else:
        p0 = source
        p0_axes = axes

    c_count = int(p0.shape[p0_axes.index("C")]) if "C" in p0_axes else 1
    selected = list(range(c_count)) if channels is None else [int(c) for c in channels if 0 <= int(c) < c_count]

    if lazy:
        if contrast_out is not None and selected:
            contrast_out.update(sampled_position_contrast_limits(p0, p0_axes, selected, rgb=rgb_ready(facts)))
        by_position, _ = split_positions_channels(p0, p0_axes)
        return by_position.get(0, [])

    if not selected:
        return [None] * c_count

    try:
        materialised = _materialize_channels(p0, p0_axes, selected)
        check_unchanged(target, facts.stamp, when="the pixels were read into memory")
    except SourceChangedError:
        raise
    except Exception as exc:
        raise OSError(_describe_file_error(target, exc)) from exc

    if contrast_out is not None:
        layer_arr_axes = [ax for ax in p0_axes if ax != "C"]
        colour = rgb_ready(facts)
        for index, arr in materialised.items():
            contrast_out[index] = sampled_contrast_limits(arr, layer_arr_axes, rgb=colour)

    return [materialised.get(index) for index in range(c_count)]


def _layer_tuple(
    facts: FileFacts,
    array,
    channel_index: int,
    load_id: str,
    shown: dict | None = None,
    contrast_limits: tuple[float, float] | None = None,
) -> LayerData:
    """One LayerData tuple, in pixel coordinates.

    ``shown`` is the blending and colormap from ``display_defaults``; both go
    into the layer and into its record, so the base can be re-derived later
    without touching a value somebody changed by hand.
    """
    colour = rgb_ready(facts)
    shown = dict(shown or {})
    layer_axes = facts.layer_axes
    names = list(facts.channel_names)
    pos0_label = facts.position_names[0] if facts.position_names else "pos0"
    pos0_raw = raw_position_name(0, pos0_label)
    name_parts = [Path(facts.path).stem]
    if pos0_raw:
        name_parts.append(pos0_label)
    if "C" in facts.axes:
        # Decided by the FULL source channel list, so which channels this read
        # happens to be loading does not change what any of them is called. An
        # unnamed channel falls back to its index, the same as one the file did
        # not describe at all.
        labels = channel_labels(names)
        name_parts.append(labels[channel_index] if channel_index < len(labels) else f"ch{channel_index}")

    record = LayerRecord(
        load_id=load_id,
        source_path=facts.path,
        position_index=0,
        channel_index=channel_index,
        coordinate_mode="pixel",
        channel_name=str(names[channel_index]) if channel_index < len(names) else "",
        blending=str(shown.get("blending", "")),
        colormap=str(shown.get("colormap", "")),
        position_name=pos0_raw,
        acquisition=layer_acquisition_metadata(facts.channel_acquisition, channel_index, facts.text_info),
    ).as_dict()
    # physical_scale carries what the file measured, so the widget can switch to
    # microns later without reopening anything. The applied scale stays 1, which
    # is what "pixel coordinates" means and what labels drawn on the layer expect.
    physical = tuple(_scaled_voxel(facts.voxel_um.get(ax), 1.0) if ax in {"Z", "Y", "X"} else None for ax in layer_axes)

    meta: dict[str, Any] = {
        "name": "_".join(name_parts),
        "scale": (1.0,) * len(layer_axes),
        "axis_labels": tuple(layer_axes),
        "rgb": colour,
        "metadata": {METADATA_KEY: record, "physical_scale": physical},
        **shown,
    }
    if contrast_limits is not None and not colour:
        meta["contrast_limits"] = contrast_limits
    return (array, meta, "image")


def _validate(tuples: list[LayerData], facts: FileFacts) -> None:
    """Refuse the whole batch rather than let napari insert half of it.

    napari does not roll back a partially inserted batch: a malformed tuple at
    position 2 leaves layer 1 in the viewer and still raises. So every tuple is
    checked before any of them is returned.

    Messages name the file by basename. The reader absolutises every path it is
    given, so interpolating it whole would put the user's directory layout into a
    string that reaches a notification, a log and a bug report.
    """
    if not tuples:
        raise OSError(f"'{Path(facts.path).name}' contains no readable image data.")
    for index, entry in enumerate(tuples):
        if not (isinstance(entry, tuple) and len(entry) == 3):
            raise OSError(
                f"napari-nd2-loader built a malformed layer at position {index} for '{Path(facts.path).name}'."
            )
        data, meta, kind = entry
        if kind != "image" or not isinstance(meta, dict):
            raise OSError(
                f"napari-nd2-loader built a malformed layer at position {index} for '{Path(facts.path).name}'."
            )
        if getattr(data, "ndim", None) is None:
            raise OSError(f"napari-nd2-loader built layer {index} with no array for '{Path(facts.path).name}'.")
        expected = len(meta["axis_labels"]) + (1 if meta["rgb"] else 0)
        if int(data.ndim) != expected:
            raise OSError(
                f"napari-nd2-loader built layer {index} with {data.ndim} dimensions against "
                f"{len(meta['axis_labels'])} axis labels for '{Path(facts.path).name}'."
            )


class ReadResult(NamedTuple):
    """One file this reader turned into layers, for whoever asked for it."""

    load_id: str
    path: str
    snapshot: dict[str, Any]
    #: The exact array objects handed to napari, in layer order. Identity is what
    #: the bridge claims layers by, so these are the objects themselves and never
    #: their ids: an id is only unique while its object is alive.
    data_objects: list[Any]


#: Where a read deposits its result, when somebody is collecting. A ContextVar
#: rather than a module dictionary: it is set for the duration of one call and
#: cannot outlive it, so a script or a headless npe2 run leaves nothing behind,
#: and it is per thread and per task rather than shared.
_collector: ContextVar[list[ReadResult] | None] = ContextVar("napari_nd2_loader_reads", default=None)


def _capture_viewer():
    """The viewer a drop is landing in, or None when this is not that situation.

    None headless, None in npe2 on its own, and None off the Qt GUI thread. The
    guarantee this plugin makes is deliberately narrow, and this is where it is
    narrowed: anything that cannot be assigned to one viewer on the GUI thread
    stays a data-only read.

    Nothing is imported here unless napari and a Qt binding are ALREADY loaded, so
    on every headless path this is two dictionary lookups and a return, and
    importing this module pulls in no Qt.
    """
    import sys

    if "napari" not in sys.modules or "qtpy" not in sys.modules:
        return None
    try:
        from ._bridge import capture_viewer

        return capture_viewer()
    except Exception as exc:
        # Never fatal. The pixels load either way, and a bridge that cannot be
        # reached costs a dock widget that does not open by itself.
        _suppressed("reach the dock-widget bridge", exc, expected=True)
        return None


def _open_tickets(viewer, collected: list[ReadResult]) -> None:
    """Tell the bridge what this read produced, or fail without failing the read.

    Nothing here may raise. The pixels are already built and about to be
    returned, and a bridge that cannot do its job costs a dock widget that does
    not open by itself, never a load.
    """
    try:
        from ._bridge import arm_timeout, on_gui_thread
        from ._registry import tickets

        # Asked again HERE, and not taken from the probe. The probe proves this
        # was the Qt GUI thread when the file was claimed, which is not the same
        # as being on it now. Off that thread the timeout below is a QTimer that
        # never starts, so a ticket opened here would hold its arrays for the life
        # of the process. An off-thread read stays data-only.
        if not on_gui_thread():
            return

        for result in collected:
            tickets.open(viewer, result.load_id, result.path, result.snapshot, result.data_objects)
        # A ticket holds its arrays alive until it seals, so every one that is
        # opened is also arranged to close, and each is closed by name. A timer
        # that abandoned everything on the viewer would disown a second load
        # opened later and still legitimately pending.
        arm_timeout(viewer, [result.load_id for result in collected])
        # napari inserts these one by one and re-tiles a gallery on every
        # insert, so the plugin's gallery goes off until the seal settles the
        # list. On the GUI thread only, which the check above has settled.
        from ._display import before_batch

        before_batch(viewer)
    except Exception as exc:
        _suppressed("hand this load to the dock-widget bridge", exc)


def _reader_bound_to(viewer) -> Callable[[PathOrPaths], list[LayerData]]:
    """``reader_function``, plus a ticket for the viewer captured at probe time.

    The viewer is held weakly. npe2 and napari may keep this callable alive well
    past the read, and a probe that was never called must leave nothing behind,
    including a reference that keeps a closed viewer in memory.
    """
    ref = weakref.ref(viewer)

    def read(path: PathOrPaths) -> list[LayerData]:
        collected: list[ReadResult] = []
        token = _collector.set(collected)
        try:
            layers = reader_function(path)
        finally:
            _collector.reset(token)

        target = ref()
        if target is not None and collected:
            _open_tickets(target, collected)
        return layers

    return read
