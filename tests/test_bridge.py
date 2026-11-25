"""Claiming the layers napari built, and opening the dock exactly once.

The reader returns LayerData tuples and napari builds the layers, so the reader
never sees the objects whose ownership it has to claim. The ticket closes that
gap by identity: it holds the exact arrays the reader returned, and a layer is
claimed when ``layer.data is`` one of them.

Metadata is never consulted for that decision. napari's Duplicate Layer copies
``layer.metadata`` verbatim, so anything written there is forged perfectly by any
copy, and a test below hands a ticket a layer carrying a correct load id and a
different array to prove the forgery is refused.

The claiming half is Qt-free and runs here against a real ``ViewerModel``. The Qt
half decides only when Qt may be touched. Its last step, showing a dock on a real
window, cannot run on this machine at all: a real ``napari.Viewer`` segfaults
offscreen here, so that step is driven against a recording stand-in and the part
that needs a window is stated as untested rather than covered by silence.
"""

from __future__ import annotations

import gc
import os
import weakref

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_nd2_loader import _bridge
from napari_nd2_loader._reader import _reader_bound_to
from napari_nd2_loader._registry import METADATA_KEY, TicketBook, registry, new_load_id


@pytest.fixture(autouse=True)
def _clean_bridge():
    _bridge.reset_for_testing()
    yield
    _bridge.reset_for_testing()


@pytest.fixture
def book():
    return TicketBook()


def _arrays(count=2, shape=(4, 6)):
    return [np.full(shape, index + 1, np.uint16) for index in range(count)]


class TestClaimingIsByIdentity:
    def test_a_layer_carrying_our_array_is_claimed(self, book) -> None:
        viewer = ViewerModel()
        data = _arrays(1)
        load_id = new_load_id()
        book.open(viewer, load_id, "a.nd2", {"path": "a.nd2"}, data)

        layer = viewer.add_image(data[0])
        sealed = book.offer(viewer, layer)

        assert sealed is not None
        assert registry.owns(viewer, layer)
        assert registry.load_id_of(viewer, layer) == load_id

    def test_an_equal_but_different_array_is_not_claimed(self, book) -> None:
        """`is`, never `==`. This is the test that fails loudly if that slips.

        Two arrays holding the same numbers are equal elementwise and are not the
        same object. Written with ``in`` or ``remove``, this comparison raises
        "truth value of an array is ambiguous" at best and claims the wrong layer
        at worst.
        """
        viewer = ViewerModel()
        ours = np.zeros((4, 6), np.uint16)
        theirs = np.zeros((4, 6), np.uint16)
        assert np.array_equal(ours, theirs) and ours is not theirs
        book.open(viewer, new_load_id(), "a.nd2", {}, [ours])

        foreign = viewer.add_image(theirs)

        assert book.offer(viewer, foreign) is None
        assert not registry.owns(viewer, foreign)
        assert book.open_count(viewer) == 1, "the ticket is still waiting for its own array"

    def test_a_forged_load_id_is_not_enough(self, book) -> None:
        """Metadata correlates. It never authenticates."""
        viewer = ViewerModel()
        ours = np.zeros((4, 6), np.uint16)
        load_id = new_load_id()
        book.open(viewer, load_id, "a.nd2", {}, [ours])

        impostor = viewer.add_image(
            np.zeros((4, 6), np.uint16),
            metadata={METADATA_KEY: {"load_id": load_id, "source_path": "a.nd2"}},
        )

        assert book.offer(viewer, impostor) is None
        assert not registry.owns(viewer, impostor)

    def test_multiplicity_is_respected(self, book) -> None:
        """Two layers over one array consume two slots, not one.

        A set of ids would collapse them, and would also match whatever the
        allocator hands out next once the first object died.
        """
        viewer = ViewerModel()
        shared = np.zeros((4, 6), np.uint16)
        book.open(viewer, new_load_id(), "a.nd2", {}, [shared, shared])

        first = viewer.add_image(shared)
        assert book.offer(viewer, first) is None, "one of two"

        second = viewer.add_image(shared)
        sealed = book.offer(viewer, second)

        assert sealed is not None
        # Both, by identity. The order is the viewer's, and the group is turned
        # over when it seals so the layer list reads the right way up, so this
        # asks which layers are in the group rather than where they sit.
        owned = registry.layers_of(viewer, sealed.load_id)
        assert len(owned) == 2
        assert {id(layer) for layer in owned} == {id(first), id(second)}


class TestTicketLifetime:
    def test_a_partly_inserted_group_never_seals(self, book) -> None:
        viewer = ViewerModel()
        data = _arrays(3)
        load_id = book.open(viewer, new_load_id(), "a.nd2", {}, data).load_id

        for array in data[:2]:
            assert book.offer(viewer, viewer.add_image(array)) is None

        assert book.open_count(viewer) == 1
        assert registry.layers_of(viewer, load_id) == [], "nothing is registered until all of it arrives"

    def test_an_unsealed_ticket_can_be_abandoned(self, book) -> None:
        viewer = ViewerModel()
        book.open(viewer, new_load_id(), "a.nd2", {}, _arrays(2))

        assert book.abandon(viewer) == 1
        assert book.open_count(viewer) == 0

    def test_a_sealed_ticket_releases_its_arrays(self, book) -> None:
        """Strong until it seals, and not one moment longer."""
        viewer = ViewerModel()
        data = _arrays(1)
        ticket = book.open(viewer, new_load_id(), "a.nd2", {}, data)

        book.offer(viewer, viewer.add_image(data[0]))

        assert ticket.expected == []
        assert book.open_count(viewer) == 0

    def test_everything_dies_with_the_viewer(self, book) -> None:
        viewer = ViewerModel()
        book.open(viewer, new_load_id(), "a.nd2", {}, _arrays(2))
        assert book.open_count(viewer) == 1

        ref = weakref.ref(viewer)
        del viewer
        gc.collect()

        assert ref() is None, "the book must not be what keeps a viewer alive"


class TestOwnershipSurvivesWhatItShould:
    def _one_group(self, book, count=2):
        viewer = ViewerModel()
        data = _arrays(count)
        ticket = book.open(viewer, new_load_id(), "a.nd2", {}, data)
        layers = [viewer.add_image(array) for array in data]
        for layer in layers:
            book.offer(viewer, layer)
        return viewer, layers, ticket.load_id

    def test_a_removed_layer_is_forgotten_even_while_something_still_holds_it(self, book) -> None:
        """Alive in a variable is not the same question as present in the viewer.

        napari goes on referring to a removed layer, so a weak reference to it
        stays alive and the registry cannot learn from that reference going away.
        It looks at the viewer's own list instead, at the two methods that
        already hold it, and drops everything it recorded about a layer that is
        not in it.

        Ownership is presence as well as provenance: a layer the user has
        deleted is not ours, and nothing about it is left for anything to ask.
        """
        viewer, layers, load_id = self._one_group(book)
        kept = layers[0]
        viewer.layers.remove(kept)

        assert kept is layers[0], "still held right here"
        assert registry.layers_of(viewer, load_id) == [layers[1]]
        assert registry.our_layers(viewer) == [layers[1]]
        assert registry.owns(viewer, kept) is False
        assert registry.load_id_of(viewer, kept) is None
        assert registry.recipe_of(viewer, kept) is None

    def test_the_bookkeeping_of_a_removed_layer_goes_with_it(self, book) -> None:
        """Its reference, its array and its recipe, all three at once.

        Nothing that describes a layer may outlive the layer's place in the
        viewer, because the next difference is computed against exactly that.
        """
        viewer, layers, load_id = self._one_group(book)
        for layer in layers:
            registry.note_recipe(viewer, layer, f"recipe for {layer.name}")
        group = registry._by_viewer[viewer][load_id]
        assert (len(group.refs), len(group.data), len(group.recipes)) == (2, 2, 2)

        viewer.layers.remove(layers[0])
        registry.layers_of(viewer, load_id)

        assert (len(group.refs), len(group.data), len(group.recipes)) == (1, 1, 1)
        assert group.recipes == [f"recipe for {layers[1].name}"]

    @pytest.mark.parametrize(
        "how",
        ["remove", "del-index", "del-slice", "pop", "clear", "remove-selected", "setitem"],
    )
    def test_every_way_a_layer_can_leave_leaves_nothing_behind(self, book, how) -> None:
        """Decided by looking, so no route out of the list has to be known in advance.

        Two of these are the reason for looking rather than listening. ``pop``
        fires a removal for something that is not one, and integer ``__setitem__``
        displaces a layer and fires no removal at all, so a listener would have to
        know every route and this has to know none.
        """
        from napari.layers import Image

        viewer, layers, load_id = self._one_group(book, count=3)
        group = registry._by_viewer[viewer][load_id]
        assert len(group.refs) == 3

        if how == "remove":
            viewer.layers.remove(layers[0])
        elif how == "del-index":
            del viewer.layers[0]
        elif how == "del-slice":
            del viewer.layers[0:2]
        elif how == "pop":
            viewer.layers.pop(0)
        elif how == "clear":
            viewer.layers.clear()
        elif how == "setitem":
            viewer.layers[0] = Image(np.zeros((4, 6), np.uint16), name="a stranger")
        else:
            viewer.layers.selection.clear()
            viewer.layers.selection.add(layers[0])
            viewer.layers.remove_selected()

        assert len(registry.layers_of(viewer, load_id)) == len(group.refs)
        assert len(group.refs) == sum(1 for layer in viewer.layers if registry.owns(viewer, layer))
        assert len(group.data) == len(group.refs)
        assert len(group.recipes) == len(group.refs)

    def test_a_layer_taken_out_and_put_back_is_still_ours(self, book) -> None:
        """How a reorder is written by hand, and a listener on removal breaks it.

        ``pop`` fires ``removed`` and ``insert`` fires ``inserted``, so anything
        acting on the removal has thrown the layer away by the time it comes back.
        Update then reads its pair as absent, loads it from the file again, and
        the original is left in the viewer owned by nobody, which is the
        duplicate the rule exists to stop.
        """
        viewer, _layers, load_id = self._one_group(book, count=3)
        moved = viewer.layers.pop(0)

        viewer.layers.insert(2, moved)

        assert moved in list(viewer.layers)
        assert registry.owns(viewer, moved) is True
        assert len(registry.layers_of(viewer, load_id)) == 3

    def test_the_same_object_in_a_second_viewer_is_not_ours_there(self, book) -> None:
        """Ownership is per viewer. The object is the same and the answer is not."""
        viewer, layers, _load_id = self._one_group(book, count=1)
        other = ViewerModel()
        other.layers.append(layers[0])

        assert registry.owns(viewer, layers[0])
        assert not registry.owns(other, layers[0])


class TestTheReaderSideOfTheTicket:
    """The closure ``get_reader`` returns, driven without a Qt window."""

    def test_the_closure_holds_the_viewer_weakly(self) -> None:
        """An uncalled reader opens no ticket and keeps no viewer."""
        from napari_nd2_loader._registry import tickets

        viewer = ViewerModel()
        ref = weakref.ref(viewer)
        callable_kept_by_npe2 = _reader_bound_to(viewer)
        assert tickets.open_count(viewer) == 0, "nothing is opened until read() runs"

        del viewer
        gc.collect()

        assert ref() is None, "an uncalled reader must not keep a viewer alive"
        assert callable_kept_by_npe2 is not None

    def test_the_collector_is_reset_even_when_the_read_raises(self, tmp_path) -> None:
        """Or the next read on this thread deposits into a list nobody will drain.

        The reset is in a `finally` for exactly this. Without it a failed read
        leaves the ContextVar set, and every later read in the same context keeps
        appending to a list that has no owner.
        """
        from napari_nd2_loader._reader import _collector, _reader_bound_to

        viewer = ViewerModel()
        read = _reader_bound_to(viewer)

        with pytest.raises(OSError):
            read(str(tmp_path / "missing.nd2"))

        assert _collector.get() is None

    def test_a_bridge_that_cannot_do_its_job_still_returns_the_pixels(self, qtbot, monkeypatch, tmp_path) -> None:
        """A bridge that fails costs a dock and never a load.

        The observer and the deferred open catch their own failures. Opening the
        ticket is the third place that has to.
        """
        from napari_nd2_loader._reader import _reader_bound_to
        from tests.test_reader_contract import SAMPLE
        from napari_nd2_loader._registry import tickets

        if not SAMPLE.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")

        def explode(*_args, **_kwargs):
            raise RuntimeError("the bridge is having a day")

        monkeypatch.setattr(tickets, "open", explode)
        viewer = ViewerModel()

        layers = _reader_bound_to(viewer)(str(SAMPLE))

        assert layers, "the pixels arrive whatever the bridge does"
        assert tickets.open_count(viewer) == 0

    def test_a_read_off_the_qt_thread_opens_no_ticket(self, qtbot) -> None:
        """``get_reader`` proved the GUI thread when the file was claimed, not now.

        Off that thread the ticket's timeout is a QTimer that never starts, so a
        ticket opened here would hold its arrays for the life of the process.
        Qt says so out loud for once: "QBasicTimer can only be used with threads
        started with QThread". The guarantee already says an off-thread read
        stays data-only, and this is where that is enforced.
        """
        import threading

        from tests.test_reader_contract import SAMPLE

        if not SAMPLE.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")

        from napari_nd2_loader._registry import tickets

        viewer = ViewerModel()
        read = _reader_bound_to(viewer)
        result: list = []

        worker = threading.Thread(target=lambda: result.append(read(str(SAMPLE))))
        worker.start()
        worker.join(timeout=120)

        assert result and result[0], "the pixels still arrive"
        assert tickets.open_count(viewer) == 0, "and nothing is left holding them"


class TestTheGuards:
    def test_a_viewer_model_session_never_reaches_qt(self, qtbot) -> None:
        """There is a QApplication here and this is its thread, and still no.

        napari populates ``current_viewer`` from its Qt main window, never from a
        ViewerModel, so a model-only session correctly reports that there is no
        viewer to show anything on.
        """
        assert _bridge.on_gui_thread() is True
        ready, why = _bridge._gui_ready()
        assert ready is False
        assert "current viewer" in why
        assert _bridge.capture_viewer() is None

    def test_a_viewer_without_a_window_is_refused(self, qtbot, monkeypatch) -> None:
        viewer = ViewerModel()
        monkeypatch.setattr(_bridge, "_current_viewer", lambda: viewer)

        ready, why = _bridge._gui_ready(viewer)

        assert ready is False
        assert "window" in why

    def test_all_four_together_admit_a_viewer_that_has_one(self, qtbot, monkeypatch) -> None:
        """A ViewerModel refuses an attribute it has no field for, so this is a
        stand-in. What the guard reads is ``.window``, and nothing else."""
        viewer = _ViewerWithWindow(_RecordingWindow(_RecordingWidget()))
        monkeypatch.setattr(_bridge, "_current_viewer", lambda: viewer)

        ready, why = _bridge._gui_ready(viewer)

        assert ready is True, why


class _ViewerWithWindow:
    """The one attribute the Qt half of the bridge reads off a viewer.

    ``ViewerModel`` is a pydantic model and refuses an attribute it has no field
    for, so the real thing cannot stand in for a viewer that has a window. A real
    ``napari.Viewer``, which has one, segfaults offscreen on this machine.
    """

    def __init__(self, window) -> None:
        self.window = window


class _RecordingWindow:
    """Records exactly what the bridge asks napari for, and nothing more."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.dock = _RecordingDock()
        self.calls: list[tuple] = []

    def add_plugin_dock_widget(self, plugin_name, widget_name=None, tabify=False):
        self.calls.append((plugin_name, widget_name, tabify))
        return self.dock, self.inner


class _RecordingDock:
    def __init__(self) -> None:
        self.shown = self.raised = 0

    def show(self) -> None:
        self.shown += 1

    def raise_(self) -> None:
        self.raised += 1


class _RecordingWidget:
    def __init__(self) -> None:
        self.prefilled: list[dict] = []

    def prefill(self, snapshot) -> None:
        self.prefilled.append(dict(snapshot))


class TestOpeningTheDock:
    """What is asked for, and of whom.

    Exactly one call, to napari, by plugin name, with its two return values used
    as they come. Searching napari's own docks for a title, or for the first
    docked widget answering to ``set_path``, finds whichever plugin's widget
    happens to match.
    """

    def _viewer(self):
        inner = _RecordingWidget()
        return _ViewerWithWindow(_RecordingWindow(inner)), inner

    def test_it_asks_napari_for_its_own_widget_by_plugin_name(self) -> None:
        """One call, by plugin name, and then the dock is shown and raised here.

        napari returns an already-docked widget as it is and does not show it.
        So a dock the user had hidden stays hidden unless this shows it, which is
        the whole reason those two calls are not left to napari.
        """
        viewer, inner = self._viewer()

        _bridge.show_prefilled(viewer, {"path": "a.nd2"})

        assert viewer.window.calls == [("napari-nd2-loader", None, False)]
        assert inner.prefilled == [{"path": "a.nd2"}]
        assert viewer.window.dock.shown == 1
        assert viewer.window.dock.raised == 1


class TestCoalescing:
    """Two files dropped without Shift are two reader calls and two tickets."""

    def _two_loads(self, viewer, book):
        first_data, second_data = _arrays(2), _arrays(2, shape=(4, 7))
        first = book.open(viewer, new_load_id(), "a.nd2", {"path": "a.nd2"}, first_data)
        second = book.open(viewer, new_load_id(), "b.nd2", {"path": "b.nd2"}, second_data)
        return (first, first_data), (second, second_data)

    def test_both_groups_and_every_layer_survive(self, book) -> None:
        """Two open tickets, and each claims only its own arrays."""
        viewer = ViewerModel()
        (first, first_data), (second, second_data) = self._two_loads(viewer, book)

        first_layers = [viewer.add_image(array) for array in first_data]
        second_layers = [viewer.add_image(array) for array in second_data]
        for layer in first_layers + second_layers:
            book.offer(viewer, layer)

        assert len(registry.layers_of(viewer, first.load_id)) == 2
        assert len(registry.layers_of(viewer, second.load_id)) == 2
        assert len(viewer.layers) == 4
        # Counts alone would pass with the two groups' layers swapped, so each
        # layer is asked which load it belongs to, and each group which layers
        # it holds. Which layers, not where they sit: a group is turned over
        # when it seals.
        for layer in first_layers:
            assert registry.load_id_of(viewer, layer) == first.load_id
        for layer in second_layers:
            assert registry.load_id_of(viewer, layer) == second.load_id
        assert {id(layer) for layer in registry.layers_of(viewer, first.load_id)} == {
            id(layer) for layer in first_layers
        }
        assert {id(layer) for layer in registry.layers_of(viewer, second.load_id)} == {
            id(layer) for layer in second_layers
        }

    def test_the_dock_is_prefilled_from_the_last_group_to_complete(self, qtbot, book) -> None:
        """Last means last to seal, not last to be asked for.

        Which of two concurrent reads finishes first is napari's business rather
        than ours, so the ordering that decides this is the one that can be
        observed: the order the tickets sealed in.
        """
        viewer = ViewerModel()
        _bridge._watch(viewer)
        (first, first_data), (second, second_data) = self._two_loads(viewer, book)

        # b.nd2 was asked for second and completes first. a.nd2 completes last,
        # so a.nd2 is what the panel is filled in from.
        for array in second_data + first_data:
            sealed = book.offer(viewer, viewer.add_image(array))
            if sealed is not None:
                _bridge._remember(viewer, sealed)

        assert second.seal_order < first.seal_order
        assert _bridge._states[viewer].pending["path"] == "a.nd2"

        # And the other order gives the other answer, or the above would pass
        # on any rule that happens to pick a.nd2.
        other = ViewerModel()
        _bridge._watch(other)
        (first, first_data), (second, second_data) = self._two_loads(other, book)

        for array in first_data + second_data:
            sealed = book.offer(other, other.add_image(array))
            if sealed is not None:
                _bridge._remember(other, sealed)

        assert first.seal_order < second.seal_order
        assert _bridge._states[other].pending["path"] == "b.nd2"


class TestEndToEnd:
    """The whole path, on a real file, with the one part that needs a window faked.

    ``get_reader`` captures the viewer, the callable it returns opens a ticket,
    napari's insert seals it, and the deferred open prefills the panel. What is
    stood in for is the window: a ``ViewerModel`` has none and a real
    ``napari.Viewer`` segfaults offscreen here, so the last call is made against
    a recorder.
    """

    def _viewer_with_window(self):
        viewer = ViewerModel()
        inner = _RecordingWidget()
        # A ViewerModel has no `window` field and pydantic refuses to add one.
        object.__setattr__(viewer, "window", _RecordingWindow(inner))
        return viewer, inner

    @pytest.fixture
    def sample(self):
        from tests.test_reader_contract import SAMPLE

        if not SAMPLE.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")
        return str(SAMPLE)

    def _drop(self, monkeypatch, viewer, path):
        """What napari does with a drop, minus napari's own plumbing."""
        from napari_nd2_loader import get_reader

        monkeypatch.setattr(_bridge, "_current_viewer", lambda: viewer)
        read = get_reader(path)
        assert read is not None
        layers = read(path)
        for data, meta, _kind in layers:
            viewer.add_image(data, **meta)
        return layers

    def test_get_reader_returns_a_bound_reader_when_a_gui_is_up(self, qtbot, monkeypatch, sample) -> None:
        from napari_nd2_loader import get_reader
        from napari_nd2_loader._reader import reader_function

        viewer, _inner = self._viewer_with_window()
        monkeypatch.setattr(_bridge, "_current_viewer", lambda: viewer)

        assert _bridge.capture_viewer() is viewer
        read = get_reader(sample)

        assert read is not None
        assert read is not reader_function, "the GUI path is a closure around the captured viewer"

    def test_every_layer_of_the_drop_ends_up_owned(self, qtbot, monkeypatch, sample) -> None:
        """Owned, and claimed on the very arrays the reader returned.

        The second is the premise the whole design rests on, checked on the real
        path.
        """
        viewer, _inner = self._viewer_with_window()

        layers = self._drop(monkeypatch, viewer, sample)

        assert len(viewer.layers) == len(layers) > 1
        assert registry.our_layers(viewer) == list(viewer.layers)
        assert len(registry.groups(viewer)) == 1
        # The reader yields source order and the group is reversed in place when
        # its ticket seals, so the layer list runs the other way. Identity is the
        # claim being checked, and it holds either way round.
        for returned, layer in zip(layers, reversed(list(viewer.layers)), strict=True):
            assert layer.data is returned[0]

    def test_the_dock_opens_once_and_is_prefilled(self, qtbot, monkeypatch, sample) -> None:
        viewer, inner = self._viewer_with_window()

        self._drop(monkeypatch, viewer, sample)
        assert inner.prefilled == [], "nothing before the event loop turns"
        qtbot.wait(50)

        assert len(viewer.window.calls) == 1
        assert len(inner.prefilled) == 1
        assert inner.prefilled[0]["path"] == sample
        assert viewer.window.dock.shown == 1

    def test_two_files_keep_both_groups_and_open_the_dock_once(self, qtbot, monkeypatch, sample, tmp_path) -> None:
        """Two files dropped without Shift are two reader calls and two tickets."""
        import shutil

        first, second = tmp_path / "one.nd2", tmp_path / "two.nd2"
        shutil.copy(sample, first)
        shutil.copy(sample, second)
        viewer, inner = self._viewer_with_window()

        self._drop(monkeypatch, viewer, str(first))
        self._drop(monkeypatch, viewer, str(second))
        qtbot.wait(50)

        assert len(registry.groups(viewer)) == 2, "both groups survive"
        assert registry.our_layers(viewer) == list(viewer.layers)
        assert len(viewer.window.calls) == 1, "one dock, however many files"
        assert inner.prefilled[-1]["path"] == str(second), "prefilled from the group that sealed last"

    def test_the_prefilled_panel_can_still_load(self, qtbot, monkeypatch, sample) -> None:
        """The whole point of the prefill, and the thing that breaks silently.

        The panel is filled in from a snapshot rather than from a file it read
        itself, so it has taken no stamp of its own. Drop the stamp from the
        snapshot and the next Load compares a baseline it never took against a
        real one, and refuses a file nothing is wrong with.
        """
        from napari_nd2_loader._widget import ND2ReaderWidget

        viewer, inner = self._viewer_with_window()
        self._drop(monkeypatch, viewer, sample)
        qtbot.wait(50)
        snapshot = inner.prefilled[-1]

        panel = ND2ReaderWidget(ViewerModel())
        qtbot.addWidget(panel)
        notes: list[str] = []
        panel._notify = notes.append
        panel.prefill(snapshot)
        assert panel._path == sample

        panel._load_into_napari()

        assert len(panel.viewer.layers) > 0, notes
        assert notes == [], notes

    def test_a_read_with_no_viewer_captured_stays_data_only(self, qtbot, monkeypatch, sample) -> None:
        """The narrow half of the guarantee. A script gets pixels and nothing else."""
        from napari_nd2_loader import get_reader
        from napari_nd2_loader._reader import reader_function
        from napari_nd2_loader._registry import tickets

        monkeypatch.setattr(_bridge, "_current_viewer", lambda: None)
        viewer, inner = self._viewer_with_window()

        read = get_reader(sample)
        assert read is reader_function
        layers = read(sample)
        for data, meta, _kind in layers:
            viewer.add_image(data, **meta)
        qtbot.wait(50)

        assert layers, "the pixels still arrive"
        assert tickets.open_count(viewer) == 0
        assert registry.our_layers(viewer) == []
        assert inner.prefilled == []
        assert viewer.window.calls == []


class TestTheBridgeSurvivesEveryRefusal:
    """Every path where the bridge decides not to act, or is asked to act on nothing.

    None of these is exotic. A viewer collected between the seal and the timer, a
    load that never lands, a viewer that will not answer about its own layers:
    each ends in a dock that did not open, which is a convenience that did not
    happen and never a failed load. The pixels are already in the viewer by then.
    """

    def test_a_viewer_collected_before_the_timer_fires(self, qtbot) -> None:
        viewer = ViewerModel()
        _bridge._watch(viewer)
        ref = weakref.ref(viewer)
        del viewer
        gc.collect()

        _bridge._open_now(ref)  # must not raise

        assert ref() is None

    def test_a_viewer_nobody_is_watching(self, qtbot) -> None:
        viewer = ViewerModel()
        _bridge._open_now(weakref.ref(viewer))
        _bridge._schedule_open(viewer)
        _bridge._remember(viewer, None)  # must not raise on any of the three

        assert viewer not in _bridge._states

    def test_a_seal_with_nothing_to_prefill_from_opens_nothing(self, qtbot, monkeypatch) -> None:
        viewer = ViewerModel()
        _bridge._watch(viewer)
        monkeypatch.setattr(_bridge, "_current_viewer", lambda: viewer)

        _bridge._open_now(weakref.ref(viewer))

        assert _bridge._states[viewer].open_scheduled is False

    def test_a_guard_that_fails_between_the_seal_and_the_timer(self, qtbot, book, monkeypatch) -> None:
        """The reason the guards are re-checked inside the callback."""
        viewer = ViewerModel()
        object.__setattr__(viewer, "window", _RecordingWindow(_RecordingWidget()))
        _bridge._watch(viewer)
        data = _arrays(1)
        ticket = book.open(viewer, new_load_id(), "a.nd2", {"path": "a.nd2"}, data)
        book.offer(viewer, viewer.add_image(data[0]))
        _bridge._remember(viewer, ticket)

        # napari stops reporting a current viewer, which is what a window closing
        # in that turn of the event loop looks like from here.
        monkeypatch.setattr(_bridge, "_current_viewer", lambda: None)
        _bridge._open_now(weakref.ref(viewer))

        assert viewer.window.calls == [], "no Qt call once a guard has gone"

    def test_a_dock_that_refuses_to_open_is_not_a_failed_load(self, qtbot, book, monkeypatch) -> None:
        class _Angry:
            def add_plugin_dock_widget(self, *args, **kwargs):
                raise RuntimeError("no dock for you")

        viewer = ViewerModel()
        object.__setattr__(viewer, "window", _Angry())
        _bridge._watch(viewer)
        data = _arrays(1)
        ticket = book.open(viewer, new_load_id(), "a.nd2", {"path": "a.nd2"}, data)
        layer = viewer.add_image(data[0])
        book.offer(viewer, layer)
        _bridge._remember(viewer, ticket)
        monkeypatch.setattr(_bridge, "_current_viewer", lambda: viewer)

        _bridge._open_now(weakref.ref(viewer))  # must not raise

        assert list(viewer.layers) == [layer], "the pixels are unaffected"

    def test_a_viewer_that_will_not_be_watched(self, qtbot) -> None:
        class _Mute:
            layers = None

        _bridge._watch(_Mute())  # must not raise

    def test_resetting_disconnects_the_observer(self, qtbot) -> None:
        """Clearing the map is not enough.

        napari 0.7.0's emitter holds the callback STRONGLY, so dropping our own
        reference leaves it connected and firing. The idempotency guard goes with
        the map, so watching the same viewer again double-connects it and one
        insert consumes two slots of a two-layer ticket.
        """
        viewer = ViewerModel()
        _bridge._watch(viewer)
        _bridge.reset_for_testing()
        _bridge._watch(viewer)

        book = TicketBook()
        data = _arrays(2)
        book.open(viewer, new_load_id(), "a.nd2", {}, data)
        book.offer(viewer, viewer.add_image(data[0]))

        assert book.open_count(viewer) == 1, "one insert must not seal a two-layer ticket"

    def test_watching_is_idempotent(self, qtbot) -> None:
        """``get_reader`` runs again for every file dropped, so this happens constantly.

        A second connection would claim every layer twice, and the second claim
        would find nothing left to claim.
        """
        viewer = ViewerModel()
        _bridge._watch(viewer)
        first = _bridge._states[viewer].observer
        for _ in range(5):
            _bridge._watch(viewer)

        assert _bridge._states[viewer].observer is first

    def test_an_observer_that_raises_does_not_unwind_into_napari(self, qtbot, monkeypatch) -> None:
        """It runs inside napari's own insert loop. Raising there fails the load."""
        viewer = ViewerModel()
        _bridge._watch(viewer)
        monkeypatch.setattr(_bridge.tickets, "offer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

        layer = viewer.add_image(np.zeros((4, 6), np.uint16))  # must not raise

        assert list(viewer.layers) == [layer]

    def test_the_timeout_abandons_only_the_load_it_was_armed_for(self, qtbot, monkeypatch) -> None:
        """Two files dropped seconds apart arm two timers.

        A ticket holds its arrays until it seals, so one must never be immortal.
        A blanket abandon from the first silently disowns the second while it is
        still legitimately pending: no registry group, no prefill, and a panel
        that cannot see its own layers.
        """
        from napari_nd2_loader._registry import tickets

        monkeypatch.setattr(_bridge, "_TICKET_TIMEOUT_MS", 10)
        viewer = ViewerModel()
        first, second = new_load_id(), new_load_id()
        tickets.open(viewer, first, "a.nd2", {}, _arrays(1))
        later = _arrays(1, shape=(4, 7))
        tickets.open(viewer, second, "b.nd2", {"path": "b.nd2"}, later)

        _bridge.arm_timeout(viewer, [first])
        qtbot.wait(80)

        assert tickets.open_count(viewer) == 1, "the second load is still pending"
        sealed = tickets.offer(viewer, viewer.add_image(later[0]))
        assert sealed is not None and sealed.load_id == second
        assert registry.our_layers(viewer) == list(viewer.layers)

    def test_the_timeout_on_a_viewer_that_has_gone(self, qtbot, monkeypatch) -> None:
        monkeypatch.setattr(_bridge, "_TICKET_TIMEOUT_MS", 10)
        viewer = ViewerModel()
        _bridge.arm_timeout(viewer, [new_load_id()])
        del viewer
        gc.collect()

        qtbot.wait(80)  # must not raise

    def test_a_full_seal_cycle_leaves_the_viewer_collectable(self) -> None:
        """The whole bridge is weak, and a seal is where a cycle would be easiest.

        The observer, the per-viewer state, the pending timer and the ticket all
        touch the viewer at once here. If any of them held it strongly, closing a
        window would leak every layer in it for the life of the process.

        In a subprocess, because pytest keeps the test function's frame alive for
        its own reporting. The frame's locals are themselves a referrer, so the
        viewer cannot be collected inside a test however carefully it is written.
        """
        import sys
        import subprocess

        code = """
import gc, weakref
import numpy as np
from qtpy.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
from napari.components import ViewerModel
from napari_nd2_loader import _bridge
from napari_nd2_loader._registry import TicketBook, new_load_id

book = TicketBook()
viewer = ViewerModel()
_bridge._watch(viewer)
data = [np.zeros((4, 6), np.uint16)]
book.open(viewer, new_load_id(), "a.nd2", {"path": "a.nd2"}, data)
sealed = book.offer(viewer, viewer.add_image(data[0]))
_bridge._remember(viewer, sealed)
_bridge._schedule_open(viewer)
assert sealed is not None
ref = weakref.ref(viewer)
del viewer, data, sealed
gc.collect()
gc.collect()
print(ref() is None, len(_bridge._states))
"""
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        )
        assert out.stdout.strip() == "True 0", out.stdout + out.stderr

    def test_napari_refusing_to_name_a_current_viewer(self, monkeypatch) -> None:
        import napari

        def explode():
            raise RuntimeError("no napari for you")

        monkeypatch.setattr(napari, "current_viewer", explode)

        assert _bridge._current_viewer() is None
        assert _bridge.capture_viewer() is None
