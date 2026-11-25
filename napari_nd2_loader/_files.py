"""Which ND2 files are open in a viewer, and what each one's selection is.

One entry per open ND2, however it arrived: dropped, opened through File, or
typed into the path field. Clicking an entry shows that file's metadata and that
file's selection. Switching entries loads nothing and changes no layer.

Per viewer, and outliving the dock. The entries belong to the viewer rather than
to the widget, because closing and reopening a dock is a thing people do and
losing every open file to it would be worse than not having the list. Weakly
keyed, so a closed viewer takes its entries with it.

Qt-free, so the whole model and the whole Update difference can be driven
headless. The widget owns the pixels on screen and nothing else.

An entry knows its layers through the identity registry, never through metadata
or names. napari's Duplicate Layer copies metadata verbatim and a user is free to
rename anything, so both would be guesses. See ``napari_nd2_loader/_registry.py``.
"""

from __future__ import annotations

import weakref
from typing import Any
from dataclasses import replace, dataclass

from ._core import apply_contrast_limits_range
from ._registry import METADATA_KEY, registry


@dataclass(frozen=True)
class Selection:
    """What one entry would load, if Update were pressed.

    Frozen, so a selection can be handed to the difference engine and to a
    preview without either of them being able to edit what the other sees.
    """

    positions: tuple[int, ...] = (0,)
    channels: tuple[int, ...] = ()
    #: ``"auto"``, ``"lazy"`` or ``"eager"``, matching the Memory radios.
    memory: str = "auto"
    #: ``"pixel"`` or ``"physical"``, matching the Units radios.
    units: str = "pixel"
    #: ``"off"``, ``"isotropic"`` or ``"custom"``, matching the Resample radios.
    resample: str = "off"
    #: Target Z, Y and X for the custom resample, in that order.
    targets: tuple[int, int, int] = (1, 1, 1)
    interpolation: str = "Linear"
    keep_ratio: bool = True

    def wanted(self) -> set[tuple[int, int]]:
        """Every (position, channel) pair this selection asks for.

        The unit the difference works in. A layer is identified by which position
        and which channel it came from, because that is what survives the user
        renaming it and what tells two layers of one file apart.
        """
        return {(p, c) for p in self.positions for c in self.channels}


@dataclass(frozen=True)
class Recipe:
    """What a layer was actually built from, recorded when the build succeeded.

    The parameters that produced a layer are not recoverable from the layer, so
    this is the only thing a selection can be compared against. Comparing a
    layer's laziness against the resolved strategy is not enough: a Resample
    change from Off to Isotropic asks for a different array while every pair
    still looks unchanged.

    Written only after a fully successful apply, so a failed or rolled-back
    update leaves the previous recipe standing and the next difference is
    computed against what is really there.

    ``shape`` and ``scale`` are outcomes rather than inputs. They are recorded
    because a bug report wants them and because they say what a resample
    produced, and they are not compared: two recipes that agree on the inputs
    agree on the outputs.
    """

    position: int
    channel: int
    #: ``"lazy"`` or ``"eager"``.
    strategy: str
    #: Normalised, so that Off and a custom shape equal to the file's own shape
    #: are the same thing and neither counts as a change. See ``normalise_resample``.
    resample: tuple
    #: ``"pixel"`` or ``"physical"``.
    coordinate_mode: str
    shape: tuple[int, ...] = ()
    scale: tuple[float, ...] = ()
    #: What the file looked like when these pixels were read. A file replaced at
    #: the same path makes every layer built from it stale.
    stamp: Any = None


@dataclass(frozen=True)
class DesiredState:
    """What the panel is currently asking for, in the terms a recipe records."""

    strategy: str
    resample: tuple
    coordinate_mode: str
    stamp: Any = None


def normalise_resample(
    selection: Selection,
    raw_shape: tuple[int, ...] | None = None,
    strategy: str | None = None,
    produced: tuple[int, ...] | None = None,
) -> tuple:
    """One value for one intent, so that equal intents compare equal.

    A lazy load is never resampled, so a resample setting on a load that
    RESOLVES lazy is not a difference and must not read as one. Keyed on the
    resolved strategy rather than on the Memory radio, because Auto is a question
    and an Auto selection that resolves lazy would otherwise record a resample
    its layer never had.

    Off and a custom target equal to the file's own shape are the same request.
    Interpolation only matters when something is actually being interpolated.

    Args:
        selection: What the panel is asking for.
        raw_shape: The file's own per-layer shape, so a custom target equal to it
            reads as Off.
        strategy: The RESOLVED strategy, ``"lazy"`` or ``"eager"``. Falls back to
            the Memory radio when a caller has not resolved it, which is only the
            path that has no widget to ask.
        produced: The shape these settings would really build, when the caller
            can work it out. Exact where the targets are not: the spin boxes are
            always Z, Y and X, so on a file whose per-layer axes are not those
            three they match ``raw_shape`` for no setting at all, and one click
            on Custom prefilled with the file's own numbers would read as a
            resample and offer to reload the group.
    """
    if (strategy or selection.memory) == "lazy":
        return ("off",)
    if produced is not None and raw_shape is not None and tuple(produced) == tuple(raw_shape):
        # Settings that build the shape the file already has interpolate nothing,
        # whichever radio says so. Covers an isotropic request on a file that is
        # already isotropic as well as a Custom target left where it was found.
        return ("off",)
    if selection.resample == "isotropic":
        return ("isotropic", selection.interpolation)
    if selection.resample == "custom":
        targets = tuple(int(value) for value in selection.targets)
        if raw_shape is not None and tuple(raw_shape[-3:]) == targets:
            return ("off",)
        return ("custom", targets, selection.interpolation)
    return ("off",)


@dataclass
class FileEntry:
    """One open ND2 in one viewer."""

    path: str
    snapshot: dict[str, Any]
    selection: Selection
    #: The registry group this entry's layers belong to, or None once they have
    #: all been deleted and before Update has loaded them again.
    load_id: str | None = None
    #: Bumped on every Update. A slow update that finishes after a newer one has
    #: started must not write its layers, and this is how it finds out.
    generation: int = 0
    #: Which open of this path this row is, counting from one. Fixed when the row
    #: is made and never renumbered, so removing the first of two does not
    #: silently turn the second into the first.
    occurrence: int = 1
    #: The pairs this row's last successful apply left in the viewer. Written by
    #: every load and every Update that went through, and by nothing else, so a
    #: pair that is in here and is not in the viewer is one somebody deleted from
    #: the layer list. That is the only way to tell a pair the user has just ticked
    #: from one this plugin built and lost, and Update says which it is in words.
    #: Not a second registry: it records what a press DID, and the registry
    #: records which objects are here now.
    applied_pairs: frozenset = frozenset()
    #: How this row's layers were actually built, ``"lazy"`` or ``"eager"``, or
    #: ``""`` for a row nothing has loaded.
    resolved_memory: str = ""
    #: Why this file could not be opened as a virtual stack, preserved across
    #: row switches so returning to this row does not forget the failure.
    lazy_failure: str = ""

    @property
    def name(self) -> str:
        """The file's own name. What the row shows is ``FileList.label``."""
        from pathlib import Path

        return Path(self.path).name

    def layers(self, viewer) -> list:
        """This entry's layers that are still in the viewer, in viewer order."""
        if self.load_id is None:
            return []
        return registry.layers_of(viewer, self.load_id)

    def is_loaded(self, viewer) -> bool:
        """Whether any of this entry's layers are still there.

        An entry whose layers the user deleted stays in the list and says so.
        Update loads it again. Dropping the entry instead would lose the
        selection, which is the thing the list exists to keep.
        """
        return bool(self.layers(viewer))

    def loaded_pairs(self, viewer) -> dict[tuple[int, int], Any]:
        """The (position, channel) pairs currently in the viewer, and their layers.

        Read from each layer's own record. That record is a description rather
        than a credential, and it is safe to read here precisely because
        membership was already decided by identity: every layer in this mapping
        came from ``registry.layers_of``.
        """
        found: dict[tuple[int, int], Any] = {}
        for layer in self.layers(viewer):
            record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
            if not isinstance(record, dict):
                continue
            try:
                key = (int(record["position_index"]), int(record["channel_index"]))
            except (KeyError, TypeError, ValueError):
                continue
            found.setdefault(key, layer)
        return found


class FileList:
    """The open ND2s of one viewer, in the order they were opened."""

    def __init__(self) -> None:
        self._entries: list[FileEntry] = []
        self._current: int = -1
        #: How many rows this path has ever had. Only ever counted up, so a row's
        #: occurrence number stays its own after another row is removed.
        self._opened: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def entries(self) -> list[FileEntry]:
        """A copy, so iterating while removing cannot skip an entry."""
        return list(self._entries)

    def add(
        self,
        path: str,
        snapshot: dict[str, Any],
        selection: Selection,
        load_id: str | None,
        viewer=None,
        *,
        reuse_empty: bool = True,
    ) -> FileEntry:
        """Record a newly opened file, and say which row it is.

        A row is one LOAD GROUP, not one path. Opening the same file twice really
        does produce two sets of layers, and one row cannot point at both: it
        would point at the newer one, leaving the older one's layers in the
        viewer with nothing able to update them, rescale them or take them away.

        Three cases, in this order. A load id this list already has is that row,
        refreshed. When ``reuse_empty`` is True, a row for this path that is not
        holding any layers takes the new load; drops pass ``reuse_empty=False``
        so a re-drop never overwrites an unloaded row's remembered selection.
        Anything else is a new row.
        """
        existing = None
        if load_id is not None:
            existing = next((entry for entry in self._entries if entry.load_id == load_id), None)
        if existing is None and reuse_empty:
            existing = next(
                (entry for entry in reversed(self._entries) if entry.path == path and not self._holding(entry, viewer)),
                None,
            )
        if existing is None and load_id is None:
            # Nothing was loaded, so this is the panel describing a file it has
            # read. It belongs to the newest row for that path if there is one.
            existing = self.find(path)
        if existing is not None:
            existing.snapshot = dict(snapshot)
            existing.selection = selection
            if load_id is not None:
                existing.load_id = load_id
            self._current = self._entries.index(existing)
            return existing

        self._opened[path] = self._opened.get(path, 0) + 1
        entry = FileEntry(
            path=path,
            snapshot=dict(snapshot),
            selection=selection,
            load_id=load_id,
            occurrence=self._opened[path],
        )
        self._entries.append(entry)
        self._current = len(self._entries) - 1
        return entry

    @staticmethod
    def _holding(entry: FileEntry, viewer) -> bool:
        """Whether this row still has layers, or True when there is no way to ask.

        Unknown is read as holding. Reusing a row that turns out to have layers
        orphans them, and making a row too many costs a line in a list.
        """
        if viewer is None:
            return entry.load_id is not None
        return entry.is_loaded(viewer)

    def find(self, path: str) -> FileEntry | None:
        """The newest entry for ``path``, or None.

        Newest, because a path with two rows has them in the order they were
        opened and the one a fresh read is describing is the last.
        """
        return next((entry for entry in reversed(self._entries) if entry.path == path), None)

    def label(self, entry: FileEntry) -> str:
        """What the row reads, told apart from the other rows for the same file.

        Numbered only when there is something to tell it apart from, because
        "sample.nd2 (1)" on its own is a question the user did not ask.
        """
        if sum(1 for candidate in self._entries if candidate.path == entry.path) < 2:
            return entry.name
        return f"{entry.name} ({entry.occurrence})"

    def remove(self, entry: FileEntry) -> bool:
        """Drop an entry from the list. Its layers are the caller's business.

        The row that was being shown goes on being shown. Clamping the index is
        not enough: removing a row ABOVE the one on screen shifts that row down
        by one, so the index has to move with it, or the panel describes its
        neighbour and Update applies one row's selection to another row's layers.
        """
        for index, candidate in enumerate(self._entries):
            if candidate is entry:
                del self._entries[index]
                if index < self._current:
                    self._current -= 1
                self._current = min(self._current, len(self._entries) - 1)
                return True
        return False

    @property
    def current(self) -> FileEntry | None:
        """The entry the widget is currently showing, or None when empty."""
        if 0 <= self._current < len(self._entries):
            return self._entries[self._current]
        return None

    def select(self, entry: FileEntry) -> bool:
        """Show this entry. Loads nothing and changes no layer."""
        for index, candidate in enumerate(self._entries):
            if candidate is entry:
                self._current = index
                return True
        return False

    def index_of(self, entry: FileEntry) -> int:
        """Where ``entry`` sits, or -1."""
        for index, candidate in enumerate(self._entries):
            if candidate is entry:
                return index
        return -1


def selection_for_a_read(snapshot: dict[str, Any]) -> Selection:
    """What the reader loaded, written as a selection the panel would produce.

    The reader takes the first position and the channels it decided to load, and
    the snapshot says which those were, so this is that. It is what makes the
    first Update after a drop find no difference. Derived here rather than in the
    widget so it stays Qt-free, and an entry exists even for a drop that happened
    with the dock closed.
    """
    loaded = snapshot.get("loaded_channels")
    if loaded is not None:
        return Selection(positions=(0,), channels=tuple(int(index) for index in loaded))
    channels = int((snapshot.get("sizes") or {}).get("C", 1) or 1)
    return Selection(positions=(0,), channels=tuple(range(max(1, channels))))


def _shape_of(layer) -> tuple[int, ...]:
    """A layer's data shape, or ``()``. Never a truth test on an array."""
    shape = getattr(getattr(layer, "data", None), "shape", None)
    return tuple(int(size) for size in shape) if shape is not None else ()


def _scale_of(layer) -> tuple[float, ...]:
    """A layer's scale, or ``()``.

    Written out rather than ``getattr(layer, "scale", ()) or ()``, because
    napari's scale is a numpy array and ``array or ()`` raises ValueError on the
    ambiguous truth value. The caller that records a load catches and logs, so
    that exception would cost the list every dropped file, silently.
    """
    scale = getattr(layer, "scale", None)
    return tuple(float(value) for value in scale) if scale is not None else ()


def note_read(viewer, path: str, snapshot: dict[str, Any], load_id: str | None, layers=None) -> FileEntry:
    """Record a load nobody drove from the panel, so the list knows about it.

    Called when a ticket seals, which is every drop, every File -> Open and every
    scripted ``viewer.open``. The list is a fact about the viewer rather than
    about the dock, so this must not need the dock to be open.
    """
    selection = selection_for_a_read(snapshot)
    if layers:
        # The reader is an apply like any other, so it records what it built
        # from. Without this the first Update after a drop finds no recipe, falls
        # back to comparing the strategy alone, and misses a resample change on
        # exactly the files people drop.
        mode = str(snapshot.get("strategy") or "lazy")
        for layer in layers:
            apply_contrast_limits_range(layer)
            record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
            if not isinstance(record, dict):
                continue
            registry.note_recipe(
                viewer,
                layer,
                Recipe(
                    position=int(record.get("position_index", 0)),
                    channel=int(record.get("channel_index", 0)),
                    strategy=mode,
                    # A reader never resamples. It hands over the file's own shape.
                    resample=("off",),
                    coordinate_mode=str(record.get("coordinate_mode", "pixel")),
                    shape=_shape_of(layer),
                    scale=_scale_of(layer),
                    stamp=snapshot.get("stamp"),
                ),
            )
    entry = for_viewer(viewer).add(path, snapshot, selection, load_id, viewer=viewer, reuse_empty=False)
    # What this read actually put in the viewer, so that a layer of it deleted by
    # hand is told apart from a pair the user has newly ticked.
    entry.applied_pairs = frozenset(entry.loaded_pairs(viewer))
    if layers:
        # A drop is an apply like any other, so it settles the memory question
        # for this group. Without it Auto is re-asked on every press and the first
        # Update after a drop offers to rebuild layers for a user who changed
        # nothing. Read off the layers rather than off the request, because a read
        # that asked for eager and fell back to lazy built lazy.
        entry.resolved_memory = "lazy" if all(is_lazy(layer) for layer in layers) else "eager"
    # The base of the composite and the gallery, now that the group is registered
    # and the right way up. Imported here because _display imports the registry.
    try:
        from ._display import watch, refresh, clamp_sliders_for_new_layers

        watch(viewer)
        refresh(viewer)
        if layers:
            clamp_sliders_for_new_layers(viewer, list(layers))
    except Exception as exc:
        from ._core import _suppressed

        _suppressed("settle how this load is shown", exc)
    return entry


def is_lazy(layer) -> bool:
    """Whether this layer's data is a dask array rather than one in memory.

    Asked by type rather than by looking for a ``compute`` attribute. Plenty of
    things have one, and the question here is specifically "did this come from
    the lazy path", which has exactly one answer.
    """
    import dask.array as da

    return isinstance(getattr(layer, "data", None), da.Array)


@dataclass(frozen=True)
class UpdatePlan:
    """What Update would do, worked out before anything is touched.

    A difference rather than a reload. The layers that stay are not rebuilt, so
    the contrast limits, colormap, gamma, opacity, blending, visibility, name and
    list position a user has set on them all survive. Rebuilding them would be
    simpler and would silently throw all of that away, which is the whole reason
    this exists.

    Six outcomes, because "reload it" and "leave it alone" are not the only two
    honest answers.
    """

    add: tuple[tuple[int, int], ...] = ()
    """Pairs to load, because nothing in the viewer answers to them."""
    keep: tuple[tuple[int, int], ...] = ()
    """Pairs already loaded exactly as asked, and left completely alone."""
    replace: tuple[tuple[int, int], ...] = ()
    """Pairs whose layer object stays and whose pixels are rebuilt.

    A strategy change or a resample change. Both produce a different array from
    the same file, so the data has to be built again, and the layer does not."""
    transform: tuple[tuple[int, int], ...] = ()
    """Pairs whose pixels are right and whose geometry is not.

    A pixels-to-microns change on its own. The array is the same array, so
    rebuilding it would read the file for nothing and would lose the display
    settings for nothing. Only ``layer.scale`` moves."""
    remove: tuple[tuple[int, int], ...] = ()
    """Pairs whose layers go."""
    conflict: tuple[tuple[int, int], ...] = ()
    """Pairs whose data object somebody has REPLACED, so this plugin will not touch it.

    ``layer.data = processed`` in the console makes that array theirs. Update may
    still rename, reorder and restyle such a layer. What it must not do is put a
    fresh read of the file over it, and it must not delete it either: a pair
    unticked while its layer holds somebody else's array is in here rather than
    in ``remove``, because throwing an array away is worse than overwriting it.

    Replacement of the object, and nothing weaker. Writing INTO the array this
    plugin put there keeps the same object and is invisible to
    ``registry.data_replaced``, so such a layer is not in here and is removed or
    rebuilt like any other."""
    held_back: tuple[tuple[int, int], ...] = ()
    """Pairs a group-wide change would have moved, refused because one layer cannot move.

    A strategy, resample or coordinate change is a change to the whole group. One
    layer of it holds somebody else's array and cannot be touched, so applying the
    change to the rest would leave a file loaded as fifteen layers with fourteen
    in microns and one in pixels, which is a broken picture rather than a choice
    anyone made.

    The pairs a press like that would ADD are in here too, and for the same
    reason: a new layer is built on the footing the panel is asking for, so
    letting it in while the rest stay where they are makes the same split by the
    other door. An add is independent of the layer somebody took over only in a
    press that is not also asking the group to move, and there it goes through.

    Removes are independent either way. Taking a layer away moves nothing."""
    refused_removal: tuple[tuple[int, int], ...] = ()
    """The pairs of ``conflict`` the user UNTICKED, so the message can say so.

    A subset of ``conflict``, kept apart from it because the two are told
    different things. A user who unticked a channel and watched it stay needs to
    hear that the untick was refused and what does work, rather than only that
    everything else was done."""
    restored: tuple[tuple[int, int], ...] = ()
    """The pairs of ``add`` that this plugin had already built and no longer has.

    A subset of ``add``, and the only part of it the user did not ask for by
    ticking something. Somebody deleted those layers from the layer list, and the
    panel has to say so rather than counting them in with the pairs a new tick
    asked for: "3 to add" over a group where two of the three are layers the user
    deleted a moment ago reads as though Update were about to do something new.

    A channel's box means "this channel is desired", so it stays ticked while one
    of its positions is missing. Nothing here unticks anything."""
    undescribed: tuple[tuple[int, int], ...] = ()
    """Pairs whose layer is ours and has lost its record, and is left as it is.

    ``layer.metadata = {}`` in the console takes the description off a layer
    without taking the layer. It is still ours by identity and the registry still
    holds the recipe it was built from, so its pair is known; what is not known
    any more is anything the record said, and nothing here rewrites it. The pair
    is NOT added again, which would put a second layer beside the first, and the
    layer is not removed, rebuilt or rescaled: it is named, and the way back is
    to delete it, after which Update loads the pair again.

    Like ``conflict``, one of these holds a group-wide change back: the layer
    cannot follow the group, and half a group moved is worse than none."""
    blocked: str = ""
    """Why Update cannot run, or ``""`` when it can."""

    @property
    def coordinates_change(self) -> bool:
        """Whether any layer's geometry moves, for the line under the button."""
        return bool(self.transform)

    def __bool__(self) -> bool:
        """Whether this plan would change anything at all."""
        return bool(self.add or self.replace or self.transform or self.remove)

    def summary(self) -> str:
        """One line saying what will happen, for the label under the button."""
        if self.blocked:
            return self.blocked
        # These two are read with the button DISABLED, because there is nothing
        # to press, so the way out has to be in the sentence itself. A
        # notification would be behind a press that cannot happen.
        stuck = len(self.conflict) + len(self.undescribed)
        if self.held_back and not self:
            return (
                f"{self._stuck_layers()}, and the other "
                f"{len(self.held_back)} would be reloaded or rescaled with {'it' if stuck == 1 else 'them'}, so "
                f"nothing will be changed. Delete {'that layer' if stuck == 1 else 'those layers'} from the "
                "layer list to go on."
            )
        if stuck and not self:
            return (
                f"{self._stuck_layers()}, so nothing will be changed. Delete "
                f"{'it' if stuck == 1 else 'them'} from the layer list to go on."
            )
        if not self:
            return "Nothing to update: the viewer already matches this selection."
        restored = ""
        if self.restored:
            count = len(self.restored)
            restored = (
                f" {count} of them {'is a layer' if count == 1 else 'are layers'} this plugin loaded and "
                f"{'that was' if count == 1 else 'that were'} deleted outside it; Update loads "
                f"{'it' if count == 1 else 'them'} again."
            )
        parts = []
        if self.add:
            parts.append(f"{len(self.add)} to add")
        if self.remove:
            parts.append(f"{len(self.remove)} to remove")
        if self.replace:
            parts.append(f"{len(self.replace)} to reload in place")
        if self.transform:
            parts.append(f"{len(self.transform)} to rescale without reloading")
        if self.keep:
            # Not the held-back ones, which are in ``keep`` so that the apply
            # leaves them alone and are named again two lines down. Counting them
            # under both headings makes a five-layer group read as six.
            untouched = [pair for pair in self.keep if pair not in set(self.held_back)]
            if untouched:
                parts.append(f"{len(untouched)} untouched")
        if self.conflict:
            parts.append(f"{len(self.conflict)} left alone: their pixels were replaced outside this plugin")
        if self.undescribed:
            count = len(self.undescribed)
            parts.append(
                f"{count} left as {'it is' if count == 1 else 'they are'}, "
                f"{'its' if count == 1 else 'their'} description was cleared"
            )
        if self.held_back:
            count = len(self.held_back)
            parts.append(
                f"{count} left as {'it is' if count == 1 else 'they are'}, "
                "because this file's layers can only be changed all together"
            )
        return ", ".join(parts) + "." + restored

    def _stuck_layers(self) -> str:
        """The layers a press cannot act on, in one clause: taken over, or undescribed."""
        clauses = []
        if self.conflict:
            count = len(self.conflict)
            one = count == 1
            clauses.append(
                f"{count} layer{'' if one else 's'} hold{'s' if one else ''} data this plugin did not put there"
            )
        if self.undescribed:
            count = len(self.undescribed)
            one = count == 1
            its = "its" if one else "their"
            clauses.append(
                f"{count} layer{'' if one else 's'} of this file {'has' if one else 'have'} lost {its} description "
                f"({its} metadata was cleared) and nothing can say how to update {'it' if one else 'them'}"
            )
        return " and ".join(clauses)


def plan_update(
    entry: FileEntry,
    viewer,
    *,
    lazy_wanted: bool,
    wanted: DesiredState | None = None,
    uncalibrated_axes: tuple[str, ...] = (),
) -> UpdatePlan:
    """Work out the difference between what is loaded and what is selected.

    Pure, and that is deliberate: every decision Update makes can be checked
    without a viewer window, a Qt event loop or a file.

    The comparison is against the RECIPE each layer was built from, not against
    the layer. The parameters that produced an array are not recoverable from the
    array, so a resample change would be invisible and Update would report that
    the viewer matches a selection it never checked.

    A layer with no recipe STOPS the group. Looking at a layer settles whether it
    is lazy and what shape it is, and stops there: it cannot settle the
    interpolation that produced it, and it cannot settle which FILE its pixels
    came from. Rebuilding it would read whatever is at the path today into a
    layer named, scaled and described by a file nobody can identify, which is the
    mixture the moved-stamp stop below refuses for a layer that DOES have a
    recipe. Unknown is not keep, and it is not rebuild either.

    Args:
        entry: The file whose selection is being applied.
        viewer: Where its layers are.
        lazy_wanted: Whether the resolved strategy for this selection is lazy.
            Passed in rather than resolved here, so the widget's single source of
            truth for every number on screen stays the single source.
        wanted: The full desired state. Built from the selection when it is not
            given, which is what a caller that only knows the strategy gets.
        uncalibrated_axes: Spatial axes without physical calibration in this
            file; suppresses impossible pixel-to-µm transforms in the plan.
    """
    selection = entry.selection
    if not selection.positions:
        return UpdatePlan(blocked="Nothing to update: tick at least one position.")
    if not selection.channels:
        return UpdatePlan(blocked="Nothing to update: tick at least one channel.")

    if wanted is None:
        strategy = "lazy" if lazy_wanted else "eager"
        wanted = DesiredState(
            strategy=strategy,
            resample=normalise_resample(selection, strategy=strategy),
            coordinate_mode=selection.units,
            stamp=(entry.snapshot or {}).get("stamp"),
        )

    asked = selection.wanted()
    present = entry.loaded_pairs(viewer)

    # A layer of ours that has lost its record is not in `present`, so without
    # this its pair would read as missing and be built a second time. The pair
    # is known through the recipe, which lives in the registry and not on the
    # layer, so the pair leaves `add` and the layer is named instead. A layer
    # with neither record nor recipe stops the group below, like one with a
    # record and no recipe: nothing can say what it is.
    described = {id(layer) for layer in present.values()}
    undescribed: list[tuple[int, int]] = []
    nameless = 0
    for layer in entry.layers(viewer):
        if id(layer) in described:
            continue
        recipe = registry.recipe_of(viewer, layer)
        if recipe is None:
            nameless += 1
            continue
        undescribed.append((int(recipe.position), int(recipe.channel)))
    if nameless:
        one = nameless == 1
        return UpdatePlan(
            blocked=(
                f"{nameless} of these layers {'has' if one else 'have'} lost {'its' if one else 'their'} "
                f"description, and nothing recorded how {'it was' if one else 'they were'} built, so nothing "
                f"was updated. Remove {'that layer' if one else 'those layers'} from the layer list and press "
                "Update again."
            )
        )

    add = tuple(sorted(asked - set(present) - set(undescribed)))
    staying = sorted(asked & set(present))
    # A pair this entry's last successful apply left in the viewer, that the panel
    # is still asking for, and that is not there. Nothing this plugin does removes
    # a layer without also rewriting `applied_pairs`, so the only way into this set
    # is somebody deleting the layer from the layer list.
    restored = tuple(pair for pair in add if pair in entry.applied_pairs)

    keep: list = []
    replace: list = []
    transform: list = []
    conflict: list = []
    moved: list = []
    unknown: list = []
    uncalibrated_skip = False

    # Unticking a channel is not permission to delete an array this plugin did
    # not put there. Overwriting one is refused below, and throwing it away is
    # worse than overwriting it. Refused in the PLAN rather than in the commit,
    # or the button goes on offering a removal it will never make.
    leaving: list = []
    refused_removal: list = []
    for pair in sorted(set(present) - asked):
        if registry.data_replaced(viewer, present[pair]):
            conflict.append(pair)
            refused_removal.append(pair)
        else:
            leaving.append(pair)
    remove = tuple(leaving)
    for pair in staying:
        layer = present[pair]
        if registry.data_replaced(viewer, layer):
            conflict.append(pair)
            continue
        recipe = registry.recipe_of(viewer, layer)
        if recipe is None:
            # Nothing recorded how this layer was made, so nothing can say which
            # file its pixels came from. Rebuilding it would read whatever is at
            # the path today into a layer keeping its name, its scale and its
            # description, which is the mixture the moved-stamp stop refuses a few
            # lines down. Every successful apply records a recipe, so this is not
            # a state a user can ask for, and it stops rather than guessing:
            # no file is read and no layer is touched.
            unknown.append(pair)
            continue
        if wanted.stamp is not None and recipe.stamp is not None and recipe.stamp != wanted.stamp:
            # The file at this path is not the one these pixels came from. A
            # reload would put the new file's pixels into layers named, scaled
            # and described by the old one, which is the mixture SourceChangedError
            # refuses everywhere else, so it stops the group instead.
            moved.append(pair)
            continue
        if recipe.strategy != wanted.strategy or recipe.resample != wanted.resample:
            replace.append(pair)
        elif recipe.coordinate_mode != wanted.coordinate_mode:
            if wanted.coordinate_mode == "physical" and uncalibrated_axes:
                uncalibrated_skip = True
                keep.append(pair)
            else:
                transform.append(pair)
        else:
            keep.append(pair)

    if unknown:
        return UpdatePlan(
            blocked=(
                f"Nothing recorded how {len(unknown)} of these layers were built, so nothing was "
                "updated. Without that, there is no saying which file their pixels came from, and "
                "reloading them would put this file's pixels into layers described by another one. "
                "Remove those layers from the layer list and open the file again."
            )
        )

    if moved:
        return UpdatePlan(
            blocked=(
                f"The file at this path is not the one {len(moved)} of these layers were read from, so "
                "nothing was updated. Reloading them would put the new file's pixels into layers "
                "described by the old one. Press Open to read it as it is now, which makes a second "
                "row of its own, or remove these layers first."
            )
        )

    if (conflict or undescribed) and (replace or transform):
        # A strategy, resample or coordinate change is a change to the whole
        # group, and one layer of it cannot be touched. Half a group in microns
        # beside half in pixels, or half reloaded at a new shape, is worse than
        # not doing it. The adds of the same press go with it: a new layer is
        # built on the footing the panel is asking for, so letting one in makes
        # the same split by the other door. An undescribed layer holds the
        # group back for the same reason: its record is gone, so it cannot
        # follow the group, and the press would refuse it at the door.
        held_back = tuple(sorted(replace + transform + list(add)))
        keep.extend(replace)
        keep.extend(transform)
        replace, transform, add = [], [], ()
        # Nothing is being added, so there is nothing to say about where the adds
        # came from. Leaving it standing named restorations the press will not make.
        restored = ()
    else:
        held_back = ()

    if uncalibrated_skip and not (add or replace or transform or remove or held_back or conflict or undescribed):
        one = len(uncalibrated_axes) == 1
        axes_text = ", ".join(uncalibrated_axes)
        return UpdatePlan(
            blocked=(
                f"Cannot switch to µm: {axes_text} {'is' if one else 'are'} uncalibrated in this file, "
                "so its layers stay in pixels."
            )
        )

    return UpdatePlan(
        add=tuple(add),
        keep=tuple(sorted(keep)),
        replace=tuple(replace),
        transform=tuple(transform),
        remove=remove,
        conflict=tuple(sorted(conflict)),
        held_back=held_back,
        refused_removal=tuple(sorted(refused_removal)),
        restored=restored,
        undescribed=tuple(sorted(undescribed)),
    )


# --- which way up a load goes --------------------------------------------
#
# The one place that knows it. The reader, the widget's load path and Update all
# derive their order from here, so they cannot disagree about it.
#
#   source (position, channel) -> index in viewer.layers -> the row the user
#                                                           reads, from the top
#
# On napari 0.7.0, ``viewer.layers`` is BOTTOM first: index 0 is the bottommost
# layer in the canvas and the LAST row of the layer list, and
# ``viewer.layers[-1]`` is the first row and is drawn on top. The panel is that
# way round because ``ReverseProxyModel`` in
# napari/_qt/containers/qt_layer_list.py sorts the source model descending on the
# row index, and the canvas agrees with the panel because
# napari/_vispy/canvas.py gives a higher list index a higher vispy draw order and
# vispy draws higher orders later. So:
#
#     row the user reads, from the top  =  len(viewer.layers) - 1 - index
#
# The user reads channels in the order the checkbox list shows them, positions
# grouped, so the top row is (position 0, channel 0). Turning that the right way
# up means viewer.layers holds the pairs DESCENDING, and a load therefore adds
# them descending: the LAST layer added is (0, 0) and lands at the top.
#
# What that costs: a script calling ``viewer.open(path, plugin=None)`` gets its
# layers in the same descending order, so ``layers[0]`` is the LAST channel.
# Every layer carries its own ``channel_index`` in its record, which is the key
# to read.


def load_order(pairs) -> list[tuple[int, int]]:
    """``(position, channel)`` pairs in the order they must be added.

    Descending, so that appending them leaves (0, 0) at the top of the layer
    list. See the block above for why that is the right way up.
    """
    return sorted(pairs, reverse=True)


def _our_indices(viewer, layers) -> list[int]:
    """Where these exact objects sit in the viewer, ascending. Identity only."""
    found = []
    for index, candidate in enumerate(list(viewer.layers)):
        if any(candidate is layer for layer in layers):
            found.append(index)
    return found


def reverse_in_place(viewer, layers) -> int:
    """Turn one group the right way up, leaving every other layer where it is.

    A reader hands napari its layers in source order and napari appends them, so
    C0 lands at the bottom of the panel. Reversing what the reader RETURNS would
    fix the panel by making a script's ``viewer.open()`` give back C7 first,
    which is an API wart paid by everyone to fix a display for one caller. So the
    reader returns source order and this puts the list the right way up
    afterwards, leaving the returned list alone.

    Public API only, and by identity only. The layers are located by ``is``, so a
    foreign layer or a duplicate is never one of them, and every layer that is
    not ours keeps the exact index it had, whether the group is contiguous,
    flanked or interleaved.

    ``move`` rather than slice assignment. Slice assignment removes and reinserts,
    which fires ``inserted`` for every layer, and the bridge listens on
    ``inserted`` and would offer this plugin its own layers back to its own
    ticket book. ``move`` fires no insertion at all and reads no block.

    Returns the number of public calls made, which is 0 when there is nothing to
    do.
    """
    positions = _our_indices(viewer, layers)
    if len(positions) < 2:
        return 0
    contiguous = positions[-1] - positions[0] == len(positions) - 1
    try:
        if contiguous:
            # One call. move_multiple takes its sources in pre-move space and
            # re-inserts them before dest in the order given, so listing them
            # back to front is the reversal.
            viewer.layers.move_multiple(list(reversed(positions)), positions[0])
            return 1
        calls = 0
        # Transpose the outer pair inwards. Every index between them is a fixed
        # point of the transposition, so a foreign layer caught in the middle
        # does not move and the plan can be computed once, up front.
        for low, high in zip(positions, reversed(positions), strict=True):
            if low >= high:
                break
            if high == low + 1:
                viewer.layers.move(high, low)
                calls += 1
                continue
            viewer.layers.move(high, low)
            viewer.layers.move(low + 1, high + 1)
            calls += 2
        return calls
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        # A viewer that will not reorder costs a layer list read the wrong way
        # up, never a load. Nothing here may fail a read.
        from ._core import _suppressed

        _suppressed("put this load's layers the right way up in the layer list", exc)
        return 0


def user_rows(viewer) -> list:
    """The viewer's layers in the order a user reads them, top row first.

    ``list(viewer.layers)`` is the raw list, which is upside down from what
    anyone sees.
    """
    try:
        return list(reversed(list(viewer.layers)))
    except (AttributeError, TypeError):
        return []


def insertion_index(viewer, entry: FileEntry, pair: tuple[int, int]) -> int | None:
    """Where a newly added layer belongs among this group's existing layers.

    A channel added back to position 1 belongs with position 1, not at the end of
    the whole layer list. Returns the viewer index to insert at, or None when
    there is nothing of this group to sit beside and appending is the only
    sensible answer.

    Computed from the group's own members and from where they ACTUALLY are, not
    from where a fresh load would have put them. Two consequences, both wanted:
    a foreign layer sitting between ours does not shift the answer, because
    foreign layers are never counted. And a user who has dragged our layers into
    an order of their own keeps it, because this looks for the neighbour to sit
    beside rather than re-sorting anything.

    Descending, because ``viewer.layers`` is bottom first. See ``load_order``.
    """
    present = entry.loaded_pairs(viewer)
    if not present:
        return None
    try:
        order = list(viewer.layers)
    except (AttributeError, TypeError):
        return None

    # Identity, never equality: napari layers do not compare by value. Through an
    # id map rather than a scan per layer, because an eighty-layer update asks
    # this once per layer it inserts and a scan makes that quadratic. Every object
    # is held by ``present`` and by ``order`` for the whole call, so no id here
    # can belong to anything else.
    by_id = {id(candidate): key for key, candidate in present.items()}
    ours: list[tuple[int, tuple[int, int]]] = [
        (index, by_id[id(layer)]) for index, layer in enumerate(order) if id(layer) in by_id
    ]
    if not ours:
        return None

    for index, key in ours:
        if key < pair:
            # The first of ours that belongs BELOW this one, so this one takes
            # its place and pushes it down.
            return index
    # Nothing of ours belongs below it, so it is the bottommost of the group.
    return ours[-1][0] + 1


#: One list per viewer, dying with it. Nothing here keeps a viewer alive, and
#: nothing here is stored on the widget, so a dock closed and reopened finds its
#: files again.
_by_viewer: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def for_viewer(viewer) -> FileList:
    """The file list belonging to ``viewer``, created on first use."""
    try:
        found = _by_viewer.get(viewer)
    except TypeError:
        # A viewer that cannot key a weak mapping. Not worth failing a load over,
        # and napari's own ViewerModel is hashable on every supported version.
        return FileList()
    if found is None:
        found = FileList()
        try:
            _by_viewer[viewer] = found
        except TypeError:
            return found
    return found


def tracked_viewer_count() -> int:
    """How many viewers currently hold a file list. For tests."""
    return len(_by_viewer)


def reset_for_testing() -> None:
    """Forget every list."""
    _by_viewer.clear()


def replace_selection(entry: FileEntry, **changes) -> Selection:
    """Set some fields of an entry's selection and return the new one."""
    entry.selection = replace(entry.selection, **changes)
    return entry.selection


__all__ = [
    "FileEntry",
    "FileList",
    "Selection",
    "UpdatePlan",
    "for_viewer",
    "insertion_index",
    "is_lazy",
    "load_order",
    "note_read",
    "plan_update",
    "replace_selection",
    "reset_for_testing",
    "reverse_in_place",
    "selection_for_a_read",
    "tracked_viewer_count",
    "user_rows",
]
