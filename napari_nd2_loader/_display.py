"""How this plugin's layers are shown together: composites, their bases, and the gallery.

A composite is one position of one file: the layers of its channels, stacked.
Within a composite every layer is ``additive`` except the bottom-most visible
one, the base, which is ``translucent_no_depth`` and paints over whatever lies
below it. So a composite sums its own channels and never those of another
position or another file; across composites the upper one hides the lower.
This is napari's own ``channel_axis`` rule applied by list position rather than
by channel index, because this plugin puts C0 at the top of the list.

The base moves with the list and with visibility, so it is re-derived after
every load, update and reorder and whenever a member is hidden or shown, and
ONLY where the layer still carries the blending this plugin recorded on it. A
value somebody changed by hand is never touched, and a layer whose record is
gone counts as theirs.

More than one position of a file in the viewer is shown as a gallery through
napari's own grid, one composite per tile, with the stride set to the number
of channels per position, negative so the tiles follow the layer list from the
top: position 0 in the top-left tile. Layer transforms are never touched. The
grid is only ever enabled by this module when it is off, and only ever
disabled by it when this module enabled it; a grid the user turned on, or
changed, is theirs and is left alone. While this module's grid is on, every
tile holds exactly one composite; the moment the layer list stops being whole
composites of one size back to back (a foreign layer, a split composite, a
second file with another channel count) the grid goes off and the state line
says why. A tile that sums two fields of view shows an image that never
existed, so it must never render: napari re-tiles on every insert, which is
why the plugin's own doors turn the grid off before they touch the list and
refresh it afterwards.

Qt-free. Per viewer, weakly keyed, and outliving the dock: a drop with the
dock closed still gets its base, and a dock reopened finds the gallery state.
"""

from __future__ import annotations

import weakref
import contextlib
from dataclasses import field, dataclass

from ._core import BASE_BLENDING, STACK_BLENDING, logger, _suppressed, format_position_label
from ._registry import METADATA_KEY, tickets, registry

#: Maximum synchronous re-entries into this module per napari event. Depth 1 is
#: the initial entry, depth 2 is one re-entry; anything deeper trips the guard.
_MAX_ENTRY_DEPTH = 2
#: Consecutive unexpected echoes after grid writes inside ``on_grid`` before the
#: deferred ping-pong guard trips.
_MAX_ECHO_MISMATCHES = 2


@dataclass
class Composite:
    """One position of one file: its layers as they sit in the viewer, bottom first."""

    load_id: str
    position: int
    layers: list
    indices: list[int]

    @property
    def contiguous(self) -> bool:
        return self.indices[-1] - self.indices[0] == len(self.indices) - 1


@dataclass
class _ViewerDisplay:
    """What this module is doing for one viewer."""

    #: Who controls the grid: ``"none"`` (nobody has touched it since the last
    #: press), ``"plugin"`` (this module enabled it and may disable it) or
    #: ``"user"`` (turned on or changed by hand; left alone from then on).
    owner: str = "none"
    #: The stride this module last wrote, so a stride somebody else wrote is
    #: told apart from one this module needs to update.
    stride: int = 0
    #: The shape the grid held immediately after this module enabled the gallery.
    written_shape: tuple[int, int] | None = None
    #: The ``(stride, shape)`` found on the grid before this module first wrote
    #: its gallery values; restored while the grid is off as soon as no gallery
    #: is possible and only if the grid still holds this module's values.
    found_grid: tuple[int, tuple[int, int]] | None = None
    #: The ``(stride, shape)`` written back when a gallery stopped being
    #: possible. If a gallery becomes possible again while the grid is off and
    #: still holds these values (and the user has not configured stride or shape
    #: by hand), this module re-applies its gallery stride.
    restored_grid: tuple[int, tuple[int, int]] | None = None
    #: True once the user edits grid stride or shape by hand; prevents
    #: re-applying the gallery stride until the user turns the grid off.
    user_configured: bool = False
    #: One-time state-line notice lifecycle for a user-configured grid:
    #: ``"none"`` -> ``"pending"`` (on hand edit) -> ``"showing"`` (emitted in
    #: state line) -> ``"shown"`` (dismissed on next Load/Update press).
    user_grid_notice: str = "none"
    #: True when ownership returned after a user-configured grid was turned off,
    #: so the next reclaimed plugin gallery resets a hand-edited fixed shape.
    reclaim_shape: bool = False
    #: Why this module's gallery is off, or ``""``. Read by the state line.
    reason: str = ""
    #: The gallery sentence for the state line, or ``""`` when there is none.
    sentence: str = ""
    #: Names composites whose bottom-most visible layer adds onto layers below.
    base_sentence: str = ""
    #: Names axes moved into range after Load, Update or a drop.
    slider_sentence: str = ""
    #: True while this module is writing blending or the grid itself, so the
    #: events those writes fire are not read as somebody else's.
    applying: bool = False
    #: The grid state this module last wrote, ``(enabled, stride, shape)``.
    #: napari's evented model DEFERS the event of a write made inside another
    #: event's handler until that handler chain ends, which is after
    #: ``applying`` is cleared, so an echo of this module's own write is told
    #: apart by value.
    intended: tuple | None = None
    #: True from the moment the user turns the grid off until they, or a
    #: press, turn it on again: the one case the state line says how the
    #: gallery comes back.
    turned_off_by_hand: bool = False
    #: A grid of the user's that a batch of this plugin's own layers paused,
    #: as ``(stride, shape)``, put back exactly when the batch is in. Not a
    #: change to their grid: napari would tile the half-landed batch into it.
    paused: tuple | None = None
    #: Above zero while one of the plugin's own doors is changing the layer
    #: list; the door refreshes once at the end.
    suspended: int = 0
    #: Synchronous nesting depth of display refreshes for this viewer.
    entry_depth: int = 0
    #: True when ``_write_grid`` actually modified a grid attribute while
    #: servicing ``on_grid`` and a deferred echo is expected next.
    expecting_echo: bool = False
    #: Consecutive ``on_grid`` deliveries that did not match ``intended`` right
    #: after ``_write_grid`` modified the grid inside ``on_grid``.
    echo_mismatch_streak: int = 0
    #: True when ``_write_grid`` actually mutated a grid attribute in this call.
    wrote_grid_in_refresh: bool = False
    #: Switched off for this viewer once the loop guard trips.
    disabled: bool = False
    #: True if the loop guard tripped on this viewer (for tests and gates).
    guard_tripped: bool = False
    watching: bool = False
    handlers: dict = field(default_factory=dict)
    #: Layers whose ``visible`` event this module listens on, with the
    #: emitter and the handler, dying with the layer.
    layer_hooks: weakref.WeakKeyDictionary = field(default_factory=weakref.WeakKeyDictionary)
    #: Who wants to know when the gallery state changes: the dock's state line.
    listeners: list = field(default_factory=list)


_states: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _state(viewer) -> _ViewerDisplay | None:
    try:
        found = _states.get(viewer)
        if found is None:
            found = _states[viewer] = _ViewerDisplay()
        return found
    except TypeError:
        return None


# --- composites -----------------------------------------------------------


def _record_of(layer) -> dict | None:
    record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
    return record if isinstance(record, dict) else None


def composites(viewer) -> tuple[list[Composite], list]:
    """Every composite in the viewer, in list order, and every layer that is in none.

    Membership is ownership by identity plus the position the layer's own
    record names. A layer of ours whose record is gone is in no composite: it is
    nobody's to blend, and it is a foreign layer to the gallery.
    """
    try:
        here = list(viewer.layers)
    except (AttributeError, TypeError):
        return [], []
    owned = registry.owners(viewer, present=here)
    found: dict[tuple[str, int], Composite] = {}
    foreign: list = []
    for index, layer in enumerate(here):
        load_id = owned.get(id(layer))
        record = _record_of(layer) if load_id is not None else None
        try:
            position = int(record["position_index"]) if record is not None else None
        except (KeyError, TypeError, ValueError):
            position = None
        if load_id is None or position is None:
            foreign.append(layer)
            continue
        key = (load_id, position)
        if key not in found:
            found[key] = Composite(load_id, position, [], [])
        found[key].layers.append(layer)
        found[key].indices.append(index)
    return sorted(found.values(), key=lambda c: c.indices[0]), foreign


# --- bases ----------------------------------------------------------------


def _visible(layer) -> bool:
    return bool(getattr(layer, "visible", True))


def _rederive_bases(viewer, state: _ViewerDisplay | None, found: list[Composite]) -> int:
    """Give every composite its base, touching only blendings this plugin recorded.

    Returns how many layers changed.
    """
    changed = 0
    for composite in found:
        visible = [layer for layer in composite.layers if _visible(layer)]
        base = visible[0] if visible else composite.layers[0]
        for layer in composite.layers:
            if state is not None:
                _hook_visibility(viewer, state, layer)
            record = _record_of(layer)
            recorded = record.get("blending") if record is not None else None
            if not recorded:
                # Nothing was recorded, so nothing is ours to change.
                continue
            current = getattr(layer, "blending", None)
            if current != recorded:
                # Changed by hand since it was recorded. Theirs now.
                continue
            wanted = BASE_BLENDING if layer is base else STACK_BLENDING
            if current == wanted:
                continue
            was_applying = state.applying if state is not None else False
            if state is not None:
                state.applying = True
            try:
                layer.blending = wanted
            except Exception as exc:
                _suppressed(f"set the blending of '{getattr(layer, 'name', '?')}'", exc)
                continue
            finally:
                if state is not None:
                    state.applying = was_applying
            # A fresh dict, because napari's Duplicate Layer hands the copy the
            # SAME record object, and writing into it would describe two layers.
            with contextlib.suppress(Exception):
                layer.metadata[METADATA_KEY] = {**record, "blending": wanted}
            changed += 1
    return changed


def _position_phrase(composite: Composite) -> str:
    """Name a composite's position, including its acquisition name when recorded."""
    for layer in composite.layers:
        record = _record_of(layer)
        raw = str(record.get("position_name") or "").strip() if isinstance(record, dict) else ""
        if raw:
            return format_position_label(composite.position, raw)
    return f"position {composite.position}"


def _sentence_head(text: str) -> str:
    """Capitalise a sentence start unless it begins with a 0-based ``pos{i}`` label."""
    if text.startswith("pos") and len(text) > 3 and text[3].isdigit():
        return text
    return f"{text[0].upper()}{text[1:]}" if text else ""


def _no_opaque_base_sentence(viewer, found: list[Composite]) -> str:
    """Name any composite whose bottom-most visible layer is additive over a visible layer below it."""
    try:
        here = list(viewer.layers)
    except (AttributeError, TypeError):
        return ""
    grid = _grid(viewer)
    grid_enabled, grid_stride, grid_shape = _grid_state(grid) if grid is not None else (False, 0, (-1, -1))
    use_tiles = bool(grid_enabled and grid_stride)
    rows, cols = grid_shape
    cells = rows * cols if rows > 0 and cols > 0 else 0
    count = len(here)

    def _tile(idx: int) -> int:
        raw = _tile_of(idx, count, grid_stride)
        return raw % cells if cells else raw

    open_composites: list[str] = []
    for composite in found:
        visible = [layer for layer in composite.layers if _visible(layer)]
        if not visible:
            continue
        bottom = visible[0]
        if str(getattr(bottom, "blending", "")) != STACK_BLENDING:
            continue
        bottom_idx = composite.indices[composite.layers.index(bottom)]
        own = {id(layer) for layer in composite.layers}
        bottom_tile = _tile(bottom_idx) if use_tiles else None
        if not any(
            id(here[i]) not in own and _visible(here[i]) and (not use_tiles or _tile(i) == bottom_tile)
            for i in range(bottom_idx)
        ):
            continue
        open_composites.append(f"{_position_phrase(composite)} of {_source_name(composite)}")
    if not open_composites:
        return ""
    if len(open_composites) == 1:
        who = open_composites[0]
        return f"{_sentence_head(who)} has no opaque base, so it adds onto the layers below."
    listed = ", ".join(open_composites[:-1]) + " and " + open_composites[-1]
    return f"{_sentence_head(listed)} have no opaque base, so they add onto the layers below."


# --- the gallery ----------------------------------------------------------


def _source_name(composite: Composite) -> str:
    from pathlib import Path

    record = _record_of(composite.layers[0]) or {}
    path = str(record.get("source_path") or "")
    return Path(path).name if path else "this file"


def _why_not_whole(found: list[Composite], foreign: list) -> str:
    """The first reason the layer list is not whole composites of one size, or ``""``."""
    if foreign:
        name = str(getattr(foreign[0], "name", "?"))
        return f"'{name}' is not part of an ND2 position"
    for composite in found:
        if not composite.contiguous:
            return (
                f"the layers of {_position_phrase(composite)} of {_source_name(composite)} "
                "are no longer together in the layer list"
            )
    sizes = [len(composite.layers) for composite in found]
    if len(set(sizes)) > 1:
        # The odd one out is named against the size most composites have; read
        # from the top of the list, the order the user reads, and a tie between
        # sizes goes to the top-most composite.
        from collections import Counter

        counts = Counter(sizes)
        usual = max(reversed(sizes), key=lambda size: counts[size])
        other = next(composite for composite in reversed(found) if len(composite.layers) != usual)
        usual_one = next(composite for composite in reversed(found) if len(composite.layers) == usual)
        return (
            f"{_position_phrase(other)} of {_source_name(other)} has {len(other.layers)} "
            f"channel{'s' if len(other.layers) != 1 else ''} where {_position_phrase(usual_one)} of "
            f"{_source_name(usual_one)} has {usual}"
        )
    return ""


def _tile_of(index: int, count: int, stride: int) -> int:
    """The tile napari gives a list index: chunks of ``|stride|`` from the bottom (positive) or the top (negative)."""
    return index // stride if stride > 0 else (count - 1 - index) // -stride


def _mixed_under(viewer, found: list[Composite], foreign: list, stride: int, shape=(-1, -1)) -> bool:
    """Whether napari's chunking at ``stride`` and ``shape`` mixes a tile.

    Mixed: two composites in one tile, a composite beside a foreign layer, or
    one composite spread over two tiles. A shape with both numbers fixed WRAPS:
    napari takes the tile index modulo rows x columns, so a grid too small for
    the composites folds the last ones onto the first. A -1 in either place
    makes napari size that side to fit, and nothing wraps.
    """
    try:
        count = len(viewer.layers)
    except (AttributeError, TypeError):
        return False
    if not stride or not count or not found:
        return False
    rows, cols = shape
    cells = rows * cols if rows > 0 and cols > 0 else 0

    def tile(index: int) -> int:
        raw = _tile_of(index, count, stride)
        return raw % cells if cells else raw

    index_of = {id(layer): index for index, layer in enumerate(list(viewer.layers))}
    tiles: dict[int, set] = {}
    for composite in found:
        seen = {tile(index) for index in composite.indices}
        if len(seen) > 1:
            return True
        tiles.setdefault(seen.pop(), set()).add(id(composite))
    for layer in foreign:
        index = index_of.get(id(layer))
        if index is not None:
            tiles.setdefault(tile(index), set()).add("foreign")
    return any(len(members) > 1 for members in tiles.values())


def _positions_per_file(found: list[Composite]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for composite in found:
        counts[composite.load_id] = counts.get(composite.load_id, 0) + 1
    return counts


def _grid(viewer):
    """The viewer's grid model: ``viewer.canvas.grid`` from 0.9, ``viewer.grid`` before (the same object)."""
    canvas = getattr(viewer, "canvas", None)
    grid = getattr(canvas, "grid", None) if canvas is not None else None
    return grid if grid is not None else getattr(viewer, "grid", None)


def _shape_of(grid) -> tuple[int, int]:
    try:
        rows, cols = grid.shape
        return int(rows), int(cols)
    except (AttributeError, TypeError, ValueError):
        return (-1, -1)


def _grid_state(grid) -> tuple:
    return (bool(getattr(grid, "enabled", False)), int(getattr(grid, "stride", 0)), _shape_of(grid))


def _write_grid(state: _ViewerDisplay, grid, *, enabled: bool, stride: int | None = None, tiles: int = 0) -> None:
    """Set the grid while marking the writes as this module's own.

    The stride first and while the grid is off, so napari never tiles the list
    at a stride this module did not mean. The stride is RECORDED whether or not
    it had to be written: a grid that already held it (napari's preference,
    a console write) is still this module's grid from here on. A shape with
    both numbers fixed that cannot hold every composite is set back to fit
    itself, because napari would wrap the last composites onto the first.
    """
    state.applying = True
    mutated = False
    try:
        if not enabled and getattr(grid, "enabled", False):
            grid.enabled = False
            mutated = True
        if stride is not None:
            if int(getattr(grid, "stride", 0)) != stride:
                grid.stride = stride
                mutated = True
            state.stride = stride
        if enabled and tiles:
            rows, cols = _shape_of(grid)
            if (state.reclaim_shape and (rows, cols) != (-1, -1)) or (rows > 0 and cols > 0 and rows * cols < tiles):
                grid.shape = (-1, -1)
                mutated = True
            state.reclaim_shape = False
        if enabled and not getattr(grid, "enabled", False):
            grid.enabled = True
            mutated = True
        if enabled:
            state.written_shape = _shape_of(grid)
        state.intended = _grid_state(grid)
        if mutated:
            state.wrote_grid_in_refresh = True
    finally:
        state.applying = False


def _restore_found_grid(state: _ViewerDisplay, grid) -> None:
    """Write back the stride and shape found before the gallery, while off.

    Only if the grid is off and still holds this module's own stride and shape.
    If the user edited either one, forget the saved values and leave the grid
    alone.
    """
    if state.found_grid is None:
        return
    found_stride, found_shape = state.found_grid
    enabled, stride_now, shape_now = _grid_state(grid)
    state.found_grid = None
    expected_shape = state.written_shape
    state.written_shape = None
    if enabled or stride_now != state.stride or (expected_shape is not None and shape_now != expected_shape):
        state.restored_grid = None
        return
    state.applying = True
    mutated = False
    try:
        if int(getattr(grid, "stride", 0)) != found_stride:
            grid.stride = found_stride
            mutated = True
        if _shape_of(grid) != tuple(found_shape):
            grid.shape = tuple(found_shape)
            mutated = True
        state.stride = 0
        state.restored_grid = (found_stride, tuple(found_shape)) if not state.user_configured else None
        state.intended = _grid_state(grid)
        if mutated:
            state.wrote_grid_in_refresh = True
    finally:
        state.applying = False


def _gallery_possible(found: list[Composite], foreign: list) -> tuple[bool, str, list[str]]:
    """Whether the list is a gallery: (multi and whole, why not, the multi-position load ids)."""
    per_file = _positions_per_file(found)
    multi = [load_id for load_id, count in per_file.items() if count > 1]
    why = _why_not_whole(found, foreign) if found else "nothing is loaded"
    return (bool(multi) and not why), why, multi


def _split_sentence(found: list[Composite]) -> str:
    """A composite whose layers were dragged apart adds onto whatever lies between them, gallery or not."""
    split = next((composite for composite in found if not composite.contiguous), None)
    if split is None:
        return ""
    return (
        f"The layers of {_position_phrase(split)} of {_source_name(split)} are no longer together in the "
        "layer list, so its channels add onto the layers between them."
    )


def _describe_users_grid(
    viewer, state: _ViewerDisplay, found: list[Composite], foreign: list, possible: bool, multi: list[str]
) -> None:
    """Words for a grid that is the user's.

    Never written while enabled. Described when its tiles do not show one
    position each (when more than one position or a foreign layer is present),
    and when they turned this module's gallery off while a gallery is still
    possible (never promise napari's button shows the positions again once no
    gallery is possible).
    """
    del multi
    grid = _grid(viewer)
    enabled, stride, shape = _grid_state(grid)
    state.reason = ""
    if not enabled and not possible and state.found_grid is not None:
        _restore_found_grid(state, grid)
        state.turned_off_by_hand = False
        enabled, stride, shape = _grid_state(grid)
    elif not enabled and possible and not state.user_configured:
        wanted = -len(found[0].layers)
        if state.restored_grid is not None and (stride, shape) == state.restored_grid:
            state.found_grid = (stride, shape)
            state.restored_grid = None
            _write_grid(state, grid, enabled=False, stride=wanted)
            state.written_shape = _shape_of(grid)
            state.turned_off_by_hand = True
            enabled, stride, shape = _grid_state(grid)
        elif state.stride and stride == state.stride and stride != wanted:
            _write_grid(state, grid, enabled=False, stride=wanted)
            state.written_shape = _shape_of(grid)
            enabled, stride, shape = _grid_state(grid)
    elif enabled and (
        state.user_configured
        or (state.restored_grid is not None and (stride, shape) != state.restored_grid)
        or (state.found_grid is not None and state.restored_grid is None and stride != state.stride)
    ):
        # User changed grid values while enabling it; drop saved plugin values.
        state.found_grid = None
        state.restored_grid = None
        state.written_shape = None

    if enabled and found and (len(found) > 1 or foreign) and _mixed_under(viewer, found, foreign, stride, shape):
        fixed = shape[0] > 0 and shape[1] > 0
        state.sentence = (
            f"The grid is yours (stride {stride}"
            + (f", shape {shape[0]} x {shape[1]}" if fixed else "")
            + ") and its tiles do not show one position each. Set the stride to the number of channels per "
            "position" + (" and the shape to fit." if fixed else ".")
        )
        if state.user_configured and state.user_grid_notice in {"pending", "showing"}:
            state.user_grid_notice = "shown"
    elif state.user_configured and found and (possible or enabled):
        if state.user_grid_notice in {"pending", "showing"}:
            state.user_grid_notice = "showing"
            if enabled:
                state.sentence = (
                    "The grid is yours because you changed its settings; the plugin will not override it "
                    "until you turn the grid off."
                )
            else:
                state.sentence = (
                    "Gallery off: the grid is yours because you changed its settings, so the plugin will not "
                    "override it. Turn the grid on and off to return it to the plugin."
                )
        else:
            state.sentence = _split_sentence(found)
    elif (
        not enabled
        and possible
        and state.turned_off_by_hand
        and not state.user_configured
        and stride == state.stride
        and not _mixed_under(viewer, found, foreign, stride, shape)
    ):
        # The grid that went off was the gallery, and a gallery is still possible
        # right now so napari's grid button really does bring it back cleanly.
        state.sentence = (
            "Gallery off: the grid was turned off by hand. "
            "Press napari's grid button to show the positions side by side again."
        )
    else:
        state.sentence = _split_sentence(found)


def _decide_gallery(viewer, state: _ViewerDisplay, found: list[Composite], foreign: list) -> None:
    grid = _grid(viewer)
    if grid is None:
        return
    if not found:
        state.slider_sentence = ""
    possible, why, multi = _gallery_possible(found, foreign)
    enabled, stride_now, shape_now = _grid_state(grid)

    if state.owner == "none" and enabled:
        # On without this module having turned it on: turned on by hand, so
        # it is theirs, gallery or not, and a batch of this module's own
        # layers pauses it rather than tiling into it.
        state.owner = "user"

    if (
        state.owner == "plugin"
        and enabled
        and (stride_now != state.stride or (state.written_shape is not None and shape_now != state.written_shape))
    ):
        # Somebody changed the stride or shape of the grid this module enabled. It is
        # theirs from here on until they turn the grid off.
        state.owner = "user"
        if not state.user_configured:
            state.user_grid_notice = "pending"
        state.user_configured = True
        state.turned_off_by_hand = False
        state.stride = 0
        state.restored_grid = None
        state.found_grid = None
        state.written_shape = None

    if (
        state.owner == "plugin"
        and not enabled
        and state.restored_grid is not None
        and (stride_now, shape_now) != state.restored_grid
    ):
        state.owner = "user"
        if not state.user_configured:
            state.user_grid_notice = "pending"
        state.user_configured = True
        state.turned_off_by_hand = False
        state.stride = 0
        state.restored_grid = None

    if state.owner == "user":
        _describe_users_grid(viewer, state, found, foreign, possible, multi)
        return

    if possible:
        per_file = _positions_per_file(found)
        state.restored_grid = None
        if state.found_grid is None:
            state.found_grid = (1, (-1, -1)) if state.reclaim_shape else (stride_now, shape_now)
        _write_grid(state, grid, enabled=True, stride=-len(found[0].layers), tiles=len(found))
        state.owner = "plugin"
        state.reason = ""
        positions = sum(per_file.values())
        shown = sum(1 for composite in found if any(_visible(layer) for layer in composite.layers))
        files = len(per_file)
        head = (
            f"{positions} positions are shown side by side, one per tile"
            if shown == positions
            else f"{shown} of {positions} positions are shown side by side, one per tile, the rest hidden"
        )
        state.sentence = head + (f", from {files} files, the last loaded first" if files > 1 else "") + "."
        return

    # No gallery wanted, or the list is not whole composites.
    if foreign:
        recovery = "Remove that layer to see the gallery again."
    elif any(not composite.contiguous for composite in found):
        recovery = "Move its layers back together in the layer list to see the gallery again."
    else:
        recovery = "Match the channel counts to see the gallery again."
    off_reason = f"Gallery off: {why}, so the tiles could not each show one position. {recovery}"
    if state.owner == "plugin":
        if enabled:
            _write_grid(state, grid, enabled=False)
            if multi:
                logger.info("napari-nd2-loader turned the position gallery off: %s.", why)
        _restore_found_grid(state, grid)
        if multi:
            state.reason, state.sentence = why, off_reason
        else:
            state.owner, state.reason, state.sentence = "none", "", _split_sentence(found)
        return

    # owner == "none", grid off
    _restore_found_grid(state, grid)
    state.reason = why if multi else ""
    state.sentence = off_reason if multi else _split_sentence(found)


# --- the public surface -----------------------------------------------------


def _disconnect_viewer(state: _ViewerDisplay) -> None:
    """Disconnect every viewer-level and layer-level handler held for ``state``."""
    hooks = list(state.handlers.values())
    for pairs in list(state.layer_hooks.values()):
        hooks.extend(pairs)
    for emitter, handler in hooks:
        with contextlib.suppress(Exception):
            emitter.disconnect(handler)
    state.handlers.clear()
    state.layer_hooks.clear()
    state.watching = False


def _trip_loop_guard(state: _ViewerDisplay, reason: str) -> None:
    """Switch display management off for this viewer once, leaving the viewer usable."""
    if state.disabled:
        return
    state.disabled = True
    state.guard_tripped = True
    state.reason = ""
    state.sentence = ""
    state.base_sentence = ""
    state.slider_sentence = ""
    state.paused = None
    _disconnect_viewer(state)
    logger.warning(
        "napari-nd2-loader disabled display management for this viewer (%s); the viewer keeps working.",
        reason,
    )


def loop_guard_tripped(viewer) -> bool:
    """Whether the re-entrancy loop guard has switched display management off for ``viewer``."""
    state = _states.get(viewer) if _hashable(viewer) else None
    return bool(state.guard_tripped) if state is not None else False


def refresh(viewer) -> int:
    """Re-derive every base and decide the gallery. Returns how many blendings changed.

    Called after every load, update and reorder, and by the handlers below.
    Never raises: a display that could not be settled costs a wrong blending on
    screen, never a load. Never touches layer pixel data and never re-enters
    itself more than once per napari event.
    """
    state = _state(viewer)
    if state is None or state.disabled:
        return 0
    if state.entry_depth >= _MAX_ENTRY_DEPTH:
        _trip_loop_guard(state, "re-entered display refresh more than once in one event")
        return 0
    state.entry_depth += 1
    try:
        try:
            grid = _grid(viewer)
            if grid is not None:
                _resume_paused(state, grid)
            found, foreign = composites(viewer)
            changed = _rederive_bases(viewer, state, found)
            _decide_gallery(viewer, state, found, foreign)
            state.base_sentence = _no_opaque_base_sentence(viewer, found)
        except Exception as exc:
            _suppressed("settle how this plugin's layers are shown", exc)
            changed = 0
        if not state.disabled:
            _tell_listeners(state)
        return changed
    finally:
        state.entry_depth -= 1


def before_batch(viewer) -> None:
    """Turn the grid off before this plugin's own layers land, one by one.

    napari re-tiles the grid on every insert and reorder, so a gallery left on
    while layers are being added holds mixed tiles until the last one is in.
    This module's own gallery is turned off and the refresh at the end turns
    it on again when it is whole. A grid of the USER'S is paused the same way
    and put back exactly as it was, stride and shape, by that refresh: it is
    not changed, only not fed half a batch.
    """
    state = _state(viewer)
    grid = _grid(viewer)
    if state is None or state.disabled or grid is None or state.owner not in {"plugin", "user"}:
        return
    with contextlib.suppress(Exception):
        enabled, stride, shape = _grid_state(grid)
        if not enabled:
            return
        if state.owner == "user":
            state.paused = (stride, shape)
        _write_grid(state, grid, enabled=False)
        state.sentence = (
            "Grid off while a file is loading." if state.owner == "user" else "Gallery off while a file is loading."
        )
        _tell_listeners(state)


def _resume_paused(state: _ViewerDisplay, grid) -> None:
    """Put back a user's grid that a batch paused, exactly as it was."""
    if state.paused is None:
        return
    stride, shape = state.paused
    state.paused = None
    if state.owner != "user":
        return
    state.applying = True
    mutated = False
    try:
        if int(getattr(grid, "stride", 0)) != stride:
            grid.stride = stride
            mutated = True
        if _shape_of(grid) != tuple(shape):
            grid.shape = tuple(shape)
            mutated = True
        if not getattr(grid, "enabled", False):
            grid.enabled = True
            mutated = True
        state.intended = _grid_state(grid)
        if mutated:
            state.wrote_grid_in_refresh = True
    finally:
        state.applying = False


def on_press(viewer) -> None:
    """A Load or Update press is a fresh request for the default gallery.

    A user who turned the grid off keeps it off through every later layer event,
    and gets the automatic gallery back on the next Load or Update once the grid
    is no longer user-configured. A grid that is ON in their hands, or edited by
    hand and not yet turned off, stays theirs.
    """
    state = _state(viewer)
    grid = _grid(viewer)
    if state is None or state.disabled or grid is None:
        return
    state.slider_sentence = ""
    if state.user_grid_notice == "showing":
        state.user_grid_notice = "shown"
    if state.owner == "user" and not getattr(grid, "enabled", False) and not state.user_configured:
        state.owner = "none"
        state.turned_off_by_hand = False
        state.restored_grid = None


@contextlib.contextmanager
def mutating(viewer):
    """Around one of the plugin's own doors: gallery off, handlers quiet, one refresh after."""
    state = _state(viewer)
    if state is None or state.disabled:
        yield
        return
    before_batch(viewer)
    state.suspended += 1
    try:
        yield
    finally:
        state.suspended -= 1
        if state.suspended == 0:
            refresh(viewer)


def gallery_sentence(viewer) -> str:
    """What the state line says about the gallery, or ``""``."""
    state = _states.get(viewer) if _hashable(viewer) else None
    return state.sentence if state is not None else ""


def gallery_tiling(viewer) -> tuple[bool, tuple[int, int] | None, int]:
    """Current plugin-owned gallery state: ``(active, shape, n_composites)``."""
    state = _states.get(viewer) if _hashable(viewer) else None
    if state is None or state.owner != "plugin":
        return (False, None, 0)
    grid = _grid(viewer)
    if grid is None or not getattr(grid, "enabled", False):
        return (False, None, 0)
    found, _foreign = composites(viewer)
    return (True, _shape_of(grid), len(found))


def base_sentence(viewer) -> str:
    """What the state line says about a composite with no opaque base, or ``""``."""
    state = _states.get(viewer) if _hashable(viewer) else None
    return state.base_sentence if state is not None else ""


def slider_sentence(viewer) -> str:
    """What the state line says about sliders moved into a new file's extent, or ``""``."""
    state = _states.get(viewer) if _hashable(viewer) else None
    return state.slider_sentence if state is not None else ""


def _layer_world_extent(layer) -> tuple[list[float], list[float]] | None:
    """Per-axis ``(lo, hi)`` world extent of ``layer``, without touching pixel data."""
    ndim = int(getattr(layer, "ndim", 0))
    if ndim <= 0:
        return None
    extent = getattr(getattr(layer, "extent", None), "world", None)
    if extent is not None:
        try:
            lo = [float(v) for v in extent[0]]
            hi = [float(v) for v in extent[1]]
            if len(lo) == ndim and len(hi) == ndim:
                return lo, hi
        except (TypeError, ValueError, IndexError):
            pass
    shape = getattr(getattr(layer, "data", None), "shape", None)
    if shape is None:
        return None
    dims = tuple(int(s) for s in shape[:-1]) if getattr(layer, "rgb", False) else tuple(int(s) for s in shape)
    if len(dims) != ndim:
        return None
    raw_scale = getattr(layer, "scale", None)
    scale = [float(v) for v in raw_scale] if raw_scale is not None and len(raw_scale) == ndim else [1.0] * ndim
    raw_trans = getattr(layer, "translate", None)
    trans = [float(v) for v in raw_trans] if raw_trans is not None and len(raw_trans) == ndim else [0.0] * ndim
    lo = list(trans)
    hi = [t + max(0, n - 1) * s for t, n, s in zip(trans, dims, scale, strict=True)]
    return lo, hi


def _new_layers_name(layers: list) -> str:
    from pathlib import Path

    for layer in layers:
        record = _record_of(layer)
        if record and record.get("source_path"):
            return Path(str(record["source_path"])).name
    return "the new layers"


def clamp_sliders_for_new_layers(viewer, layers: list) -> list[tuple[str, int]]:
    """Move only empty non-displayed axes into the middle of ``layers``' world extent.

    Called after Load, Update (when layers were added), or a drop. Never
    connects to ``viewer.dims.events`` and never touches axes whose current
    position already lies inside the new layers' world extent.
    """
    state = _state(viewer)
    dims = getattr(viewer, "dims", None)
    if dims is None or not layers:
        if state is not None and state.slider_sentence:
            state.slider_sentence = ""
            _tell_listeners(state)
        return []

    try:
        ndim = int(getattr(dims, "ndim", 0))
        if ndim <= 0:
            return []
        raw_displayed = getattr(dims, "displayed", None)
        if raw_displayed is not None:
            displayed = {int(i) for i in raw_displayed}
        else:
            ndisplay = min(ndim, int(getattr(dims, "ndisplay", 2)))
            displayed = set(range(ndim - ndisplay, ndim))
        not_displayed = [ax for ax in range(ndim) if ax not in displayed]
        if not not_displayed:
            if state is not None and state.slider_sentence:
                state.slider_sentence = ""
                _tell_listeners(state)
            return []

        raw_point = getattr(dims, "point", None)
        if raw_point is not None and len(raw_point) == ndim:
            points = [float(v) for v in raw_point]
            use_world = True
        else:
            raw_step = getattr(dims, "current_step", None)
            if raw_step is None or len(raw_step) != ndim:
                return []
            points = [float(v) for v in raw_step]
            use_world = False

        extents: list[tuple[int, list[float], list[float], tuple[str, ...]]] = []
        for layer in layers:
            ext = _layer_world_extent(layer)
            if ext is None:
                continue
            l_ndim = len(ext[0])
            labels = tuple(str(a) for a in (getattr(layer, "axis_labels", None) or ()))
            extents.append((ndim - l_ndim, ext[0], ext[1], labels))

        moved: list[tuple[str, int]] = []
        dims_labels = tuple(str(a) for a in (getattr(dims, "axis_labels", None) or ()))
        for ax in not_displayed:
            spans = []
            ax_name = ""
            for offset, lo_vec, hi_vec, labels in extents:
                j = ax - offset
                if 0 <= j < len(lo_vec):
                    spans.append((lo_vec[j], hi_vec[j]))
                    if not ax_name and j < len(labels) and labels[j]:
                        ax_name = labels[j]
            if not spans:
                continue
            lo = min(s[0] for s in spans)
            hi = max(s[1] for s in spans)
            cur = points[ax]
            if lo - 1e-9 <= cur <= hi + 1e-9:
                continue
            mid = 0.5 * (lo + hi)
            if use_world and callable(getattr(dims, "set_point", None)):
                dims.set_point(ax, mid)
            else:
                step_now = list(getattr(dims, "current_step", tuple(round(p) for p in points)))
                step_now[ax] = round(mid)
                dims.current_step = tuple(step_now)
            cur_step = getattr(dims, "current_step", None)
            new_step = int(cur_step[ax]) if cur_step is not None and ax < len(cur_step) else round(mid)
            if not ax_name:
                ax_name = dims_labels[ax] if ax < len(dims_labels) and dims_labels[ax] else f"axis {ax}"
            moved.append((ax_name, new_step))
    except Exception as exc:
        _suppressed("bring newly loaded layers into view", exc)
        return []

    if state is not None:
        old = state.slider_sentence
        if not moved:
            state.slider_sentence = ""
        else:
            fname = _new_layers_name(layers)
            if len(moved) == 1:
                ax_name, step_val = moved[0]
                state.slider_sentence = f"Moved the {ax_name} slider to {step_val} so {fname} is in view."
            else:
                joined = ", ".join(f"{a} to {s}" for a, s in moved[:-1]) + f" and {moved[-1][0]} to {moved[-1][1]}"
                state.slider_sentence = f"Moved sliders ({joined}) so {fname} is in view."
        if state.slider_sentence != old:
            _tell_listeners(state)
    return moved


def gallery_owner(viewer) -> str:
    state = _states.get(viewer) if _hashable(viewer) else None
    return state.owner if state is not None else "none"


def _hashable(viewer) -> bool:
    try:
        hash(viewer)
    except TypeError:
        return False
    return True


def add_listener(viewer, callback) -> None:
    """Call ``callback()`` after every refresh. Held weakly when it is a bound method."""
    state = _state(viewer)
    if state is None:
        return
    ref = weakref.WeakMethod(callback) if hasattr(callback, "__self__") else weakref.ref(callback)
    # Equality, not identity: a bound method is a new object on every attribute
    # access, and two of them are equal when they bind the same function to the
    # same object.
    if all(existing() != callback for existing in state.listeners):
        state.listeners.append(ref)


def remove_listener(viewer, callback) -> None:
    state = _states.get(viewer) if _hashable(viewer) else None
    if state is None:
        return
    state.listeners = [ref for ref in state.listeners if ref() is not None and ref() != callback]


def _tell_listeners(state: _ViewerDisplay) -> None:
    alive = []
    for ref in state.listeners:
        callback = ref()
        if callback is None:
            continue
        alive.append(ref)
        try:
            callback()
        except Exception as exc:
            _suppressed("tell the panel the gallery changed", exc)
    state.listeners = alive


# --- events ---------------------------------------------------------------


def watch(viewer) -> None:
    """Follow the viewer's layer list and grid, once per viewer.

    Idempotent, because the dock, the bridge and a seal all ask for it. Every
    handler holds the viewer weakly and does nothing while one of the plugin's
    own doors is in the middle of changing the list, while a drop's ticket is
    still open (the seal refreshes), or while this module is writing itself.
    """
    state = _state(viewer)
    if state is None or state.disabled or state.watching:
        return
    ref = weakref.ref(viewer)

    def on_layers(event=None) -> None:  # noqa: ARG001 - signal signature
        target = ref()
        if target is None:
            return
        found = _states.get(target)
        if found is None or found.disabled or found.applying or found.suspended:
            return
        with contextlib.suppress(Exception):
            if tickets.open_count(target) > 0:
                # A reader's batch is landing layer by layer; the seal refreshes.
                return
        refresh(target)

    def on_grid(kind: str):
        def handler(event=None) -> None:  # noqa: ARG001 - signal signature
            target = ref()
            if target is None:
                return
            found = _states.get(target)
            if found is None or found.disabled or found.applying:
                return
            grid = _grid(target)
            enabled, stride, _shape = _grid_state(grid)
            if found.intended is not None and _grid_state(grid) == found.intended:
                # The deferred echo of this module's own write. Kept, because
                # one write can echo more than once (stride, shape, enabled);
                # a real change below clears it, and nobody can change the
                # grid to the intended state without changing it away first.
                found.expecting_echo = False
                found.echo_mismatch_streak = 0
                return
            if found.expecting_echo:
                found.echo_mismatch_streak += 1
                if found.echo_mismatch_streak >= _MAX_ECHO_MISMATCHES:
                    _trip_loop_guard(found, "unexpected repeated grid events after writing grid")
                    return
            else:
                found.echo_mismatch_streak = 0
            found.expecting_echo = False
            found.intended = None
            # A real change by hand, so nothing this module remembered about
            # their grid from before a batch still holds.
            found.paused = None
            if kind in ("stride", "shape"):
                if not found.user_configured:
                    found.user_grid_notice = "pending"
                found.user_configured = True
                found.reclaim_shape = False
                found.turned_off_by_hand = False
                found.stride = 0
                found.restored_grid = None
                found.found_grid = None
                found.written_shape = None
            if kind == "enabled":
                if not enabled and found.user_configured:
                    # Ownership returns to the plugin after the user turns the grid off;
                    # the next Load or Update that makes a gallery possible re-applies it.
                    found.user_configured = False
                    found.user_grid_notice = "none"
                    found.reclaim_shape = True
                    found.turned_off_by_hand = False
                    found.stride = 0
                    found.restored_grid = None
                    found.found_grid = None
                    found.written_shape = None
                else:
                    found.turned_off_by_hand = not enabled
            found.wrote_grid_in_refresh = False
            if (
                kind == "enabled"
                and enabled
                and found.stride
                and stride == found.stride
                and not found.user_configured
                and found.owner != "plugin"
            ):
                # The grid button, on again, with the stride this module wrote
                # still in place. When the list IS a gallery, that is the
                # gallery asked for again and it comes back under this
                # module's rule. When it is not (one position, a foreign
                # layer, nothing of ours), the press is theirs: the grid stays
                # on as they asked and is described if its tiles mix, never
                # turned off under their finger.
                composites_now, foreign_now = composites(target)
                possible, _why, _multi = _gallery_possible(composites_now, foreign_now)
                if possible:
                    found.owner = "plugin"
                    refresh(target)
                    if found.wrote_grid_in_refresh and not found.disabled:
                        found.expecting_echo = True
                    return
            # Somebody else wrote the grid, or turned it off. It is theirs.
            if found.owner in {"plugin", "none"}:
                found.owner = "user"
                found.reason, found.sentence = "", ""
            refresh(target)
            if found.wrote_grid_in_refresh and not found.disabled:
                found.expecting_echo = True

        return handler

    connected = {}
    try:
        events = viewer.layers.events
        # `reordered` fires once per move and once per move_multiple, so
        # `moved` would only double the work. `changed` is `layers[i] = other`.
        for name in ("inserted", "removed", "reordered", "changed"):
            emitter = getattr(events, name, None)
            if emitter is not None:
                emitter.connect(on_layers)
                connected[("layers", name)] = (emitter, on_layers)
        grid_events = getattr(_grid(viewer), "events", None)
        for name in ("enabled", "stride", "shape"):
            emitter = getattr(grid_events, name, None)
            if emitter is not None:
                handler = on_grid(name)
                emitter.connect(handler)
                connected[("grid", name)] = (emitter, handler)
    except Exception as exc:
        for emitter, handler in connected.values():
            with contextlib.suppress(Exception):
                emitter.disconnect(handler)
        _suppressed("follow the viewer's layer list for the display rules", exc)
        return
    state.handlers = connected
    state.watching = True


def _hook_visibility(viewer, state: _ViewerDisplay, layer) -> None:
    """Re-derive the layer's composite on visibility or blending changes, once per layer."""
    try:
        if layer in state.layer_hooks:
            return
    except TypeError:
        return
    events = getattr(layer, "events", None)
    if events is None:
        return
    ref = weakref.ref(viewer)

    def on_layer_prop(event=None) -> None:  # noqa: ARG001 - signal signature
        target = ref()
        if target is None:
            return
        found = _states.get(target)
        if found is None or found.disabled or found.applying or found.suspended:
            return
        refresh(target)

    connected: list[tuple] = []
    for attr in ("visible", "blending"):
        emitter = getattr(events, attr, None)
        if emitter is None:
            continue
        try:
            emitter.connect(on_layer_prop)
            connected.append((emitter, on_layer_prop))
        except Exception as exc:
            _suppressed(f"follow {attr} of '{getattr(layer, 'name', '?')}'", exc)
    if connected:
        state.layer_hooks[layer] = connected


def reset_for_testing() -> None:
    """Disconnect from every viewer and forget every state."""
    for state in list(_states.values()):
        _disconnect_viewer(state)
    _states.clear()


__all__ = [
    "Composite",
    "add_listener",
    "base_sentence",
    "before_batch",
    "clamp_sliders_for_new_layers",
    "composites",
    "gallery_owner",
    "gallery_sentence",
    "gallery_tiling",
    "loop_guard_tripped",
    "mutating",
    "on_press",
    "refresh",
    "remove_listener",
    "reset_for_testing",
    "slider_sentence",
    "watch",
]
