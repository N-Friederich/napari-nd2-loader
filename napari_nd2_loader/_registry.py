"""Which layers this plugin loaded, decided by object identity.

Metadata cannot answer that question. napari's Duplicate Layer and Split Stack
copy ``layer.metadata`` verbatim, load id included, so a copy of one of our
layers carries a perfect forgery of our own mark. Anything keyed on metadata
hands the copy the same answer as the original.

So ownership is a set of weak references to the actual layer objects, per
viewer, per load. A copy is a different object and is therefore not ours,
whatever its metadata says. Renaming or reordering a layer does not change its
identity, so a group survives both, which is what it should do.

A group holds references to layers that are IN the viewer, and to no others. A
reference to a layer that has left is dropped along with the array this plugin
last put in it and the recipe it was built from, all three together, so nothing
here describes a layer that is not there. Ownership is therefore presence as well
as provenance: a layer the user has deleted is not ours.

Decided by LOOKING, at the moments this module already has the viewer's layer
list in its hand, and never by listening. A signal would have to name every route
a layer can take out of the list, and napari 0.7.0 has one that fires nothing at
all (``viewer.layers[0] = other`` displaces a layer and emits ``changed``) and
one that fires a removal for something that is not one (``pop`` followed by
``insert`` is how a reorder is written by hand, and the layer comes back).
Looking answers all of them without knowing any of them.

Two lifetimes, and they are not the same one:

* A layer removed from a viewer is collected LATE, never promptly. napari 0.7.0
  layers sit in reference cycles, so dropping the last reference frees nothing:
  fifty removed one at a time, by pop, by clear, by a slice assignment or by the
  trash button, stay alive until a CYCLIC collection runs, and one survives even
  then, the most recently removed, held by the viewer's own slicing state. So a
  weak reference going stale is a truthful signal that a layer is gone and an
  unreliable signal that it is still here, which is why presence is looked up
  rather than inferred from one.
* Everything here dies with the viewer, because the viewer is a weak key and the
  layers are weak values. Nothing in this module keeps a viewer or a layer alive.

Qt-free on purpose. The reader imports it, and the reader runs headless.
"""

from __future__ import annotations

import uuid
import weakref
from typing import Any
from dataclasses import field, dataclass

from ._core import _suppressed

#: Where the per-layer description lives in ``layer.metadata``. Namespaced, so it
#: cannot collide with another plugin's keys. It is a description and never a
#: credential: nothing decides ownership by reading it.
METADATA_KEY = "napari_nd2_loader"


@dataclass(frozen=True)
class LayerRecord:
    """What one layer is, for anything that needs to describe it.

    Written into ``layer.metadata[METADATA_KEY]`` so a script, a bug report or a
    future exporter can see where a layer came from. A copy of a layer carries a
    copy of this, which is exactly why it is not what ownership is decided on.
    """

    load_id: str
    source_path: str
    position_index: int
    channel_index: int
    #: ``"pixel"`` or ``"physical"``. Stored explicitly rather than inferred from
    #: ``scale == 1``, because a file calibrated at exactly 1.0 um per voxel is
    #: physical and would be read as pixels by any such inference.
    coordinate_mode: str
    #: The name the FILE wrote for this channel, unchanged and with no index
    #: bracket on it. The layer's own name may carry one, because a file is free
    #: to give several channels the same name, and it may have been renamed by
    #: hand. This is what the acquisition called it. Defaulted, so positional
    #: construction still works.
    channel_name: str = ""
    #: The blending and colormap this plugin gave the layer, or ``""`` when it
    #: gave none. The blending is re-derived after every load, update and
    #: reorder, and ONLY where the layer still carries the value recorded here:
    #: a value somebody changed by hand is never touched, and a layer whose
    #: record is gone counts as theirs. The colormap is recorded for the same
    #: reason and for bug reports; nothing re-derives it.
    blending: str = ""
    colormap: str = ""
    #: Normalised position name from the file (whitespace collapsed), or ``""`` when unnamed or equal to ``pos{i}``.
    position_name: str = ""
    #: Per-channel acquisition facts (with magnification provenance) and Nikon text info.
    acquisition: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """A plain dict, so ``layer.metadata`` stays ordinary data."""
        out: dict[str, Any] = {
            "load_id": self.load_id,
            "source_path": self.source_path,
            "position_index": self.position_index,
            "channel_index": self.channel_index,
            "coordinate_mode": self.coordinate_mode,
            "channel_name": self.channel_name,
            "blending": self.blending,
            "colormap": self.colormap,
        }
        if self.position_name:
            out["position_name"] = self.position_name
        if self.acquisition is not None:
            out["acquisition"] = {
                **self.acquisition,
                "modality": list(self.acquisition.get("modality") or []),
                "text_info": dict(self.acquisition.get("text_info") or {}),
            }
        return out


@dataclass
class _Group:
    """One load: weak references to its layers, and what the file said."""

    refs: list[weakref.ReferenceType] = field(default_factory=list)
    #: What this plugin last put in each layer's ``data``, weakly, one entry per
    #: entry in ``refs``. Weakly on purpose: the layer holds the array, so the
    #: reference lives exactly as long as the answer is worth having, and a layer
    #: the user deleted does not leave its pixels behind in here. None where the
    #: object could not be referenced weakly at all, which is read as "no opinion"
    #: rather than as evidence of anything.
    data: list[weakref.ReferenceType | None] = field(default_factory=list)
    #: What each layer was built from, one entry per entry in ``refs``, written
    #: only after a fully successful apply. None where nothing recorded it, which
    #: the difference reads as "no opinion" rather than as evidence of a change.
    recipes: list[Any] = field(default_factory=list)
    #: Enough of the file's metadata to refill the widget without reopening it.
    #: The bridge prefills from here, so a drag and drop reads the file once.
    snapshot: dict[str, Any] = field(default_factory=dict)
    #: Entries whose layer is not in the viewer at the moment, kept so that a
    #: layer taken OUT and put straight back is not lost. Holds nothing strongly:
    #: a weak reference to the layer, a weak reference to the array it held, and
    #: the recipe. Nothing here is ever reported as loaded. There is no count
    #: limit: an entry for a layer that is really gone goes stale and is reaped.
    released: list[tuple] = field(default_factory=list)

    def align(self) -> None:
        """Make the three parallel lists the same length.

        They are written by different callers at different times, and pruning has
        to remove the same index from all three, so they are squared up first.
        """
        for parallel in (self.data, self.recipes):
            while len(parallel) < len(self.refs):
                parallel.append(None)
            del parallel[len(self.refs) :]

    def keep_only(self, present_ids: set[int]) -> int:
        """Park every entry whose layer is not one of these, and take back any that returned.

        Parked rather than dropped, because a look can happen WHILE a layer is
        out. ``viewer.layers.pop(0)`` followed by ``insert`` is how a reorder is
        written by hand, and the removal it fires reaches this plugin's own
        selection listener synchronously, so a layer dropped here would be
        forgotten before ``insert`` runs and Update would load a second copy.

        AN ENTRY IS DROPPED WHEN ITS LAYER IS GONE, NEVER BECAUSE THERE ARE TOO
        MANY OF THEM. Staleness is enough on its own: a removed layer is
        collected once nothing holds it, so an entry for a layer the user really
        deleted goes stale by itself and is reaped in the loop below, while an
        entry for a layer somebody is still holding is the one a reorder needs
        kept.

        Compared by ``id``, which is safe here and only here: the caller holds
        the viewer's own list for the duration, so every id in the set belongs to
        an object that is alive, and every referent is held in a local while its
        own id is taken. Identity by ``is`` over the whole list would be
        quadratic, and this runs at every look at a group.

        Returns how many entries left the group, which is 0 for the resting
        state and for a layer that only went as far as the parking and back.
        """
        self.align()
        if self.released:
            still_out = []
            for ref, data, recipe in self.released:
                layer = ref()
                if layer is None:
                    continue
                if id(layer) in present_ids:
                    self.refs.append(ref)
                    self.data.append(data)
                    self.recipes.append(recipe)
                else:
                    still_out.append((ref, data, recipe))
            self.released = still_out

        alive = [ref() for ref in self.refs]
        keep = [index for index, layer in enumerate(alive) if layer is not None and id(layer) in present_ids]
        gone = len(self.refs) - len(keep)
        if gone:
            # A set, and hoisted out of the loop: at four hundred layers a list
            # scan per layer is 160000 membership tests for one look.
            kept = set(keep)
            for index, layer in enumerate(alive):
                if index not in kept and layer is not None:
                    self.released.append((self.refs[index], self.data[index], self.recipes[index]))
            self.refs = [self.refs[index] for index in keep]
            self.data = [self.data[index] for index in keep]
            self.recipes = [self.recipes[index] for index in keep]
        return gone


def _weak(value):
    """A weak reference to ``value``, or None when it cannot carry one.

    numpy and dask arrays both can. Anything that cannot is recorded as no
    opinion rather than as a failure.
    """
    if value is None:
        return None
    try:
        return weakref.ref(value)
    except TypeError:
        return None


def new_load_id() -> str:
    """A load id that cannot collide with another process, module reload or run.

    A counter restarts at 1 on a module reload and collides with ids already on
    live layers. uuid4 does not.
    """
    return str(uuid.uuid4())


class LoadRegistry:
    """Per-viewer ownership, decided by identity."""

    def __init__(self) -> None:
        self._by_viewer: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def prune(self, viewer, present: list | None = None) -> int:
        """Forget every layer of this viewer that is no longer in its layer list.

        Its reference, the array this plugin last put in it, and the recipe it was
        built from, all three, because a recipe describing a layer that is not
        there is exactly the stale state this exists to prevent.

        Called from the two methods that already hold the viewer's list, so a
        look at any group tidies every group and no caller has to remember to.
        A layer that left and came back, which is how a reorder is written by
        hand, is present when the next look happens and is therefore never
        dropped at all.

        Returns how many entries went, which is 0 for the resting state.
        """
        groups = self._by_viewer.get(viewer)
        if not groups:
            return 0
        here = self._present(viewer) if present is None else present
        present_ids = {id(layer) for layer in here}
        return sum(group.keep_only(present_ids) for group in groups.values())

    def register(self, viewer, load_id: str, layers: list, snapshot: dict[str, Any] | None = None) -> None:
        """Record that ``layers`` are one load of ours in ``viewer``."""
        groups = self._by_viewer.setdefault(viewer, {})
        groups[load_id] = _Group(
            refs=[weakref.ref(layer) for layer in layers],
            data=[_weak(getattr(layer, "data", None)) for layer in layers],
            recipes=[None for _layer in layers],
            snapshot=dict(snapshot or {}),
        )

    def adopt(self, viewer, load_id: str, layers: list, snapshot: dict[str, Any] | None = None) -> None:
        """Add layers to an existing load, or start one if it is not there yet.

        Update adds to a group rather than replacing it, so the layers already in
        it keep their place and their record. A load id whose group has gone,
        because every one of its layers was deleted, is started again here rather
        than treated as an error: that is exactly the entry the file list keeps so
        that Update can load it again.
        """
        groups = self._by_viewer.setdefault(viewer, {})
        group = groups.get(load_id)
        if group is None:
            group = groups[load_id] = _Group(snapshot=dict(snapshot or {}))
        elif snapshot:
            group.snapshot = dict(snapshot)
        group.refs.extend(weakref.ref(layer) for layer in layers)
        group.data.extend(_weak(getattr(layer, "data", None)) for layer in layers)
        group.recipes.extend(None for _layer in layers)

    def note_data(self, viewer, layer, data) -> None:
        """Record that this plugin has just put ``data`` in ``layer``.

        Called after Update swaps a layer's array in place, so that the next
        question about whether the user has taken the layer over is asked against
        what was actually put there rather than against what was put there first.
        """
        for group in (self._by_viewer.get(viewer) or {}).values():
            for index, ref in enumerate(group.refs):
                if ref() is layer:
                    while len(group.data) <= index:
                        group.data.append(None)
                    group.data[index] = _weak(data)
                    return

    def note_recipe(self, viewer, layer, recipe) -> None:
        """Record what this layer was built from, after the build succeeded.

        Kept beside the ownership reference rather than in ``layer.metadata``,
        because a duplicate copies metadata verbatim and would arrive carrying a
        perfect claim about how it was made. It was not made by this plugin at
        all, and a difference that believed it would act on somebody's copy.
        """
        for group in (self._by_viewer.get(viewer) or {}).values():
            for index, ref in enumerate(group.refs):
                if ref() is layer:
                    while len(group.recipes) <= index:
                        group.recipes.append(None)
                    group.recipes[index] = recipe
                    return

    def recipe_of(self, viewer, layer):
        """What this layer was built from, or None when nothing recorded it."""
        for group in (self._by_viewer.get(viewer) or {}).values():
            for index, ref in enumerate(group.refs):
                if ref() is layer:
                    return group.recipes[index] if index < len(group.recipes) else None
        return None

    def data_replaced(self, viewer, layer) -> bool:
        """Whether the OBJECT in this layer's ``data`` is a different one.

        ``layer.data = processed`` in napari's console is a real thing people do,
        and the array is theirs from that moment. Update may still rename,
        reorder and restyle such a layer. What it must not do is throw the array
        away and put a fresh read of the file back.

        THE GUARANTEE IS ABOUT REPLACEMENT AND NOT ABOUT WRITING, and both exits
        of this function are why: each compares the OBJECT, and the object is
        exactly what an in-place write preserves. ``layer.data = other`` is seen.
        ``layer.data[...] = 0``, ``layer.data[0, 0] = 1``, ``layer.data *= 2``
        and ``np.copyto(layer.data, other)`` are not, including the case where
        every pixel now differs and the object is still the one this plugin put
        there.

        Anything else that keeps the object is outside this too. An
        ``ndarray.resize(refcheck=False)`` that changes ndim, or a reassigned
        ``.dtype``, leaves an array the recipe no longer describes while this
        still answers False. Such a layer is not a conflict, so unticking its
        channel deletes it and a resample or strategy change writes over it.
        Seeing that would mean holding a copy or a checksum of every array, which
        costs the memory this whole area exists to bound.

        False when there is no opinion to give: a layer that is not ours, or one
        whose array could not be referenced weakly. Accusing on no evidence would
        block an update for no reason.
        """
        for group in (self._by_viewer.get(viewer) or {}).values():
            for index, ref in enumerate(group.refs):
                if ref() is not layer:
                    continue
                recorded = group.data[index] if index < len(group.data) else None
                if recorded is None:
                    return False
                held = recorded()
                if held is None:
                    # THIS IS THE BRANCH THAT ANSWERS. The array is recorded
                    # WEAKLY and the layer holds the only strong reference to it,
                    # so `layer.data = other` drops that reference and this
                    # weakref is already dead by the time anything asks.
                    return True
                # Reached when somebody else is still holding the array this
                # plugin put there, which a view or a second name does. Identity
                # again, and the same rule: a different object is theirs.
                return held is not getattr(layer, "data", None)
        return False

    def forget(self, viewer, load_id: str) -> None:
        """Drop one load, for instance after it has been rolled back."""
        groups = self._by_viewer.get(viewer)
        if groups is not None:
            groups.pop(load_id, None)

    def owns(self, viewer, layer) -> bool:
        """Whether this exact object is one this plugin loaded and is still there.

        Presence and provenance are the same question here, because a removal
        drops the reference. A layer the user has deleted is no longer ours.
        """
        return self.load_id_of(viewer, layer) is not None

    def load_id_of(self, viewer, layer) -> str | None:
        """The load ``layer`` belongs to, or None if it is not ours.

        Identity, not equality. napari layers do not compare by value, and a
        duplicate carries identical metadata, so ``is`` is the only question with
        a correct answer.
        """
        for load_id, group in (self._by_viewer.get(viewer) or {}).items():
            for ref in group.refs:
                if ref() is layer:
                    return load_id
        return None

    def layers_of(self, viewer, load_id: str) -> list:
        """The layers of one load that are still in the viewer, in viewer order.

        Both conditions are checked. A weak reference can still be alive for a
        layer the user deleted, because napari layers sit in reference cycles and
        nothing frees them until a cyclic collection runs, so membership is
        looked up in the viewer's own list.
        """
        group = (self._by_viewer.get(viewer) or {}).get(load_id)
        if group is None:
            return []
        here = self._present(viewer)
        self.prune(viewer, present=here)
        # Held for the duration, so every id in the set belongs to a live object
        # and cannot have been handed to something else. Identity by ``is`` over
        # the whole list would be quadratic, and an eighty-layer update asks this
        # once per layer it inserts.
        alive = [ref() for ref in group.refs]
        ours = {id(layer) for layer in alive if layer is not None}
        return [layer for layer in here if id(layer) in ours]

    def groups(self, viewer) -> list[str]:
        """Load ids that still have at least one layer in the viewer, oldest first."""
        return [load_id for load_id in (self._by_viewer.get(viewer) or {}) if self.layers_of(viewer, load_id)]

    def snapshot_of(self, viewer, load_id: str) -> dict[str, Any]:
        """What the file said when this load was made, for refilling the widget."""
        group = (self._by_viewer.get(viewer) or {}).get(load_id)
        return dict(group.snapshot) if group else {}

    def owners(self, viewer, present: list | None = None) -> dict[int, str]:
        """``id(layer) -> load_id`` for every layer of ours in the viewer, in one pass.

        For callers that walk the whole layer list once: ``load_id_of`` per
        layer would scan every group for every layer. The ids are safe for the
        same reason as in ``layers_of``: the caller holds the viewer's list for
        the duration, so every id belongs to a live object.
        """
        here = self._present(viewer) if present is None else present
        self.prune(viewer, present=here)
        alive: dict[int, str] = {}
        for load_id, group in (self._by_viewer.get(viewer) or {}).items():
            for ref in group.refs:
                layer = ref()
                if layer is not None:
                    alive[id(layer)] = load_id
        return {id(layer): alive[id(layer)] for layer in here if id(layer) in alive}

    def our_layers(self, viewer) -> list:
        """Every layer in the viewer that this plugin loaded, in viewer order."""
        here = self._present(viewer)
        self.prune(viewer, present=here)
        return [layer for layer in here if self.owns(viewer, layer)]

    @staticmethod
    def _present(viewer) -> list:
        """The viewer's layers, or an empty list if it will not say."""
        try:
            return list(viewer.layers)
        except (AttributeError, TypeError):
            return []


#: One registry for the process. The reader writes to it and the widget reads
#: from it, and they are never in the same object graph.
registry = LoadRegistry()


@dataclass
class Ticket:
    """One load the reader has produced, waiting for napari to insert it.

    The reader returns LayerData tuples and napari builds the layers, so the
    reader never sees the objects it will have to claim ownership of. The ticket
    is what closes that gap: it records the exact data objects the reader
    returned, and the insert observer claims a layer when ``layer.data is`` one
    of them.

    Identity, and only identity. Metadata correlates and never authenticates:
    napari's Duplicate Layer copies ``layer.metadata`` verbatim, so a mark put
    there is forged perfectly by any copy. ``layer.data is data`` survives the
    whole plugin path, for the numpy array of an eager read and for the dask
    array of a lazy one.

    Strong references on purpose, until the ticket seals. A weak reference to the
    array the reader just returned can die between the return and the insert, and
    a ticket whose expectations have evaporated claims nothing and never seals.
    """

    load_id: str
    path: str
    snapshot: dict[str, Any]
    #: The data objects still waiting to be seen, one entry per layer. A list
    #: rather than a set of ids, so two layers sharing one array consume two
    #: slots, and so an id that a dead object has already released cannot be
    #: matched by whatever the allocator hands out next.
    expected: list[Any]
    #: Layers claimed so far, in the order napari inserted them.
    found: list[Any] = field(default_factory=list)
    #: How many layers this load was always going to produce.
    size: int = 0
    #: When this ticket sealed, relative to every other. None while it is open.
    seal_order: int | None = None


class TicketBook:
    """Open tickets, per viewer, and the order in which they sealed.

    Qt-free, so the whole claiming half can be driven against a plain
    ``ViewerModel``. The Qt side does nothing but decide when it is allowed to
    look at the result.
    """

    def __init__(self) -> None:
        self._by_viewer: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._seals = 0

    def open(self, viewer, load_id: str, path: str, snapshot: dict[str, Any], data_objects: list) -> Ticket:
        """Record that ``viewer`` is about to receive these exact arrays."""
        ticket = Ticket(
            load_id=load_id,
            path=path,
            snapshot=dict(snapshot),
            expected=list(data_objects),
            size=len(data_objects),
        )
        self._by_viewer.setdefault(viewer, {})[load_id] = ticket
        return ticket

    def offer(self, viewer, layer) -> Ticket | None:
        """Claim ``layer`` for a ticket if it is one this plugin produced.

        Returns the ticket if this layer completed it, and None otherwise --
        including when the layer is nothing of ours, which is the ordinary case
        for every other layer anyone adds.
        """
        data = getattr(layer, "data", None)
        if data is None:
            return None
        for ticket in list((self._by_viewer.get(viewer) or {}).values()):
            for index, candidate in enumerate(ticket.expected):
                # `is`, never `==`. A numpy array compares elementwise and a dask
                # array builds a graph, so `in` and `remove` are both wrong here.
                if candidate is data:
                    ticket.expected.pop(index)
                    ticket.found.append(layer)
                    if not ticket.expected:
                        return self._seal(viewer, ticket)
                    return None
        return None

    def _seal(self, viewer, ticket: Ticket) -> Ticket:
        """Hand the load to the registry and let go of the arrays."""
        self._seals += 1
        ticket.seal_order = self._seals
        registry.register(viewer, ticket.load_id, ticket.found, snapshot=ticket.snapshot)
        # The file list learns about every load, however it arrived, and this is
        # the one place every load passes through. Imported here rather than at
        # the top because _files imports this module, and done at all because an
        # entry has to exist for a drop that happened with the dock closed.
        # Nothing here may fail a load: a list that missed one entry is a much
        # smaller problem than layers that never arrived.
        try:
            from ._files import note_read, reverse_in_place

            # Only now, when the ticket is complete, and only for the layers this
            # ticket claimed by identity. An incomplete ticket never reaches here.
            reverse_in_place(viewer, ticket.found)
            note_read(viewer, ticket.path, ticket.snapshot, ticket.load_id, ticket.found)
        except Exception as exc:  # pragma: no cover - defended, not expected
            _suppressed("record this load in the viewer's file list", exc)
        self._by_viewer.get(viewer, {}).pop(ticket.load_id, None)
        return ticket

    def abandon(self, viewer, load_id: str | None = None) -> int:
        """Drop tickets that will never seal, and say how many went.

        Called on error, on timeout and whenever the bridge decides it is done.
        A ticket left open holds its arrays alive, so nothing may open one it does
        not also arrange to close.
        """
        tickets = self._by_viewer.get(viewer)
        if not tickets:
            return 0
        if load_id is None:
            count = len(tickets)
            tickets.clear()
            return count
        return 1 if tickets.pop(load_id, None) is not None else 0

    def open_count(self, viewer) -> int:
        """How many tickets are still waiting. Zero is the resting state."""
        return len(self._by_viewer.get(viewer) or {})


#: One book for the process, beside the registry it feeds.
tickets = TicketBook()
