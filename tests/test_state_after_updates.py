"""What must still be true after the second and the third press of Update.

A leak that only appears once a group has been added to and taken from is
invisible to a test that starts from a clean load. These drive the real
``QPushButton`` through sequences of presses and assert the invariants of
``tests/_invariants.py`` after every one.

The file is a stand-in and the viewer, the layers, the widget and the button are
all real. Free memory is pinned, because Auto reads it on every press and a
sequence whose outcome depends on what else is running on the machine is not a
test.
"""

from __future__ import annotations

import gc
import math
import random
import pathlib

import numpy as np
import pytest
from napari.components import ViewerModel

import napari_nd2_loader._core as core_module
import napari_nd2_loader._utils as utils_module
import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _files, _settings
from napari_nd2_loader._files import for_viewer
from napari_nd2_loader._widget import ND2ReaderWidget, _ElidingButton
from napari_nd2_loader._registry import registry

from ._fakes import make_nd2_class, patch_nd2_file
from ._invariants import check, orphans, check_all, violations

#: Big enough that ten positions of eight channels stay well under it, so Auto
#: gives the same answer for every selection in these sequences and a reload
#: caused by Auto changing its mind cannot be mistaken for a bookkeeping leak.
PINNED_FREE_BYTES = 64 * 1024**3

CHANNEL_NAMES = ("Blank", "cy5", "Blank", "mCherry", "GFP", "Blank", "DAPI", "Blank")

#: The real ND2 the reader needs, since it opens files with the real nd2 module.
SAMPLE = pathlib.Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader" / "header_test1.nd2"


@pytest.fixture(autouse=True)
def _clean():
    _settings.reset_for_testing()
    _files.reset_for_testing()
    yield
    _settings.reset_for_testing()
    _files.reset_for_testing()


@pytest.fixture
def panel(qtbot, monkeypatch, tmp_path):
    """A ten-position eight-channel panel over a real path, with nothing to ask."""

    def build(positions=10, channels=8, shape=(2, 6, 6), free=PINNED_FREE_BYTES):
        full = (positions, channels, *shape)
        data = np.arange(math.prod(full), dtype=np.uint16).reshape(full)
        patch_nd2_file(
            monkeypatch,
            widget_module,
            make_nd2_class(
                data,
                ("P", "C", "Z", "Y", "X"),
                voxel=(2.0, 0.5, 0.5),
                channel_names=CHANNEL_NAMES[:channels],
            ),
        )
        for module in (core_module, utils_module, widget_module):
            monkeypatch.setattr(module, "available_ram_bytes", lambda: free)
        viewer = ViewerModel()
        widget = ND2ReaderWidget(viewer)
        qtbot.addWidget(widget)
        # Shown, because napari shows a dock it adds and every modal this panel
        # raises is refused rather than asked when nobody can see it.
        widget.show()
        said: list[str] = []
        widget._notify = said.append
        # Every modal answered, because a dialog nobody can press blocks the run.
        # None of these sequences is meant to reach one: the pinned free memory
        # is far above anything a 6 x 6 x 2 stand-in can ask for.
        widget._confirm_update_peak = lambda _plan: True
        widget._confirm_eager_over_budget = lambda: True
        widget._confirm_eager_after_lazy_failure = lambda _bytes: True
        # A real file at a real path, because the Open button checks the
        # filesystem before it reads anything. What is inside it is never read.
        path = tmp_path / "sample.nd2"
        path.write_bytes(b"never read, the ND2File class is a stand-in")
        widget.set_path(str(path))
        return widget, viewer, said

    return build


def tick(boxes, wanted) -> None:
    for index, box in enumerate(boxes):
        box.setChecked(index in wanted)


def select(widget, positions, channels) -> None:
    """Both tick lists at once, which is what most of a sequence's steps do."""
    tick(widget._position_checkboxes, positions)
    tick(widget._channel_checkboxes, channels)


def press(widget) -> bool:
    """Press Update, and say whether it was allowed to do anything."""
    enabled = widget._update_button.isEnabled()
    widget._update_button.click()
    return enabled


def drive(widget, viewer, steps, *, unsettled: set[int] = frozenset()) -> None:
    """Apply each change, press, and check every invariant afterwards."""
    for index, (label, change) in enumerate(steps, start=1):
        change()
        enabled = press(widget)
        entry = widget._entry()
        assert entry is not None, f"press {index} ({label}) left no entry in the file list"
        check(
            viewer,
            entry,
            where=f"press {index}, {label}",
            wanted=widget._wanted_state(widget.resolve_strategy().mode),
            settled=enabled and index not in unsettled,
        )


class TestSequencesOfAddsAndRemoves:
    """Each step a press of the real button."""

    def test_add_a_position_then_remove_the_first(self, panel) -> None:
        widget, viewer, _said = panel()
        everything = set(range(8))
        drive(
            widget,
            viewer,
            [
                ("position 0, all eight channels", lambda: select(widget, {0}, everything)),
                ("tick position 2 as well", lambda: tick(widget._position_checkboxes, {0, 2})),
                ("untick position 0", lambda: tick(widget._position_checkboxes, {2})),
            ],
        )

        assert len(viewer.layers) == 8
        assert sorted(widget._entry().loaded_pairs(viewer)) == [(2, channel) for channel in range(8)]

    def test_untick_and_re_tick_a_channel_then_add_a_position(self, panel) -> None:
        widget, viewer, _said = panel()
        everything = set(range(8))
        drive(
            widget,
            viewer,
            [
                ("position 0, all eight channels", lambda: select(widget, {0}, everything)),
                ("untick channel 3", lambda: tick(widget._channel_checkboxes, everything - {3})),
                ("re-tick channel 3", lambda: tick(widget._channel_checkboxes, everything)),
                ("add position 2", lambda: tick(widget._position_checkboxes, {0, 2})),
            ],
        )

        assert len(viewer.layers) == 16
        pairs = sorted(widget._entry().loaded_pairs(viewer))
        assert pairs == [(position, channel) for position in (0, 2) for channel in range(8)]


class TestWhatTheSecondAndThirdPressLeaveBehind:
    def test_add_then_remove_the_same_position(self, panel) -> None:
        widget, viewer, _said = panel()
        drive(
            widget,
            viewer,
            [
                ("four channels of position 0", lambda: select(widget, {0}, {0, 1, 2, 3})),
                ("add position 5", lambda: tick(widget._position_checkboxes, {0, 5})),
                ("remove position 5", lambda: tick(widget._position_checkboxes, {0})),
            ],
        )
        assert len(viewer.layers) == 4

    def test_switch_position_then_switch_back(self, panel) -> None:
        widget, viewer, _said = panel()
        drive(
            widget,
            viewer,
            [
                ("four channels of position 0", lambda: select(widget, {0}, {0, 1, 2, 3})),
                ("switch to position 3", lambda: tick(widget._position_checkboxes, {3})),
                ("switch back to position 0", lambda: tick(widget._position_checkboxes, {0})),
            ],
        )
        assert len(viewer.layers) == 4

    def test_a_conflict_layer_present_across_three_updates(self, panel) -> None:
        widget, viewer, said = panel()

        def take_one_over_and_add_a_channel():
            layer = next(iter(viewer.layers))
            layer.data = np.zeros_like(np.asarray(layer.data))
            tick(widget._channel_checkboxes, {0, 1, 2, 3, 4})

        drive(
            widget,
            viewer,
            [
                ("four channels of position 0", lambda: select(widget, {0}, {0, 1, 2, 3})),
                ("take one layer over, then add a channel", take_one_over_and_add_a_channel),
                ("add another channel", lambda: tick(widget._channel_checkboxes, {0, 1, 2, 3, 4, 5})),
            ],
        )
        assert any("did not put there" in message for message in said)

    def test_two_updates_where_the_first_is_rolled_back(self, panel) -> None:
        widget, viewer, said = panel()
        original = widget._insert_layer
        calls = {"n": 0}

        def failing(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected failure on the second insert")
            return original(*args, **kwargs)

        def sabotage():
            widget._insert_layer = failing
            tick(widget._channel_checkboxes, {0, 1, 2, 3, 4, 5, 6})

        def repair():
            widget._insert_layer = original
            tick(widget._channel_checkboxes, {0, 1, 2, 3, 4, 5, 6})

        drive(
            widget,
            viewer,
            [
                ("four channels of position 0", lambda: select(widget, {0}, {0, 1, 2, 3})),
                ("add three channels, the second insert fails", sabotage),
                ("the same update again, nothing failing", repair),
            ],
            # The rolled-back press deliberately leaves work still to do, which
            # is what "the viewer is as it was" means.
            unsettled={2},
        )

        assert any("could not be updated" in message for message in said)
        assert len(viewer.layers) == 7


class TestTwentyPressesOfRandomSelections:
    """Seeded, so a failure is a sequence somebody can replay rather than a rumour."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_nothing_goes_stale(self, panel, seed) -> None:
        widget, viewer, _said = panel()
        rng = random.Random(seed)
        for index in range(1, 21):
            positions = {value for value in range(10) if rng.random() < 0.25}
            channels = {value for value in range(8) if rng.random() < 0.4}
            select(widget, positions, channels)
            enabled = press(widget)
            entry = widget._entry()
            if entry is None:
                # Nothing has ever been loaded, so there is no group to check.
                assert not viewer.layers
                continue
            check(
                viewer,
                entry,
                where=f"seed {seed}, press {index}, positions={sorted(positions)} channels={sorted(channels)}",
                wanted=widget._wanted_state(widget.resolve_strategy().mode),
                settled=enabled,
            )
        assert not orphans(viewer)

    def test_the_bookkeeping_does_not_grow_with_the_presses(self, panel) -> None:
        """Twenty presses of a group of four leave four references, not eighty."""
        widget, viewer, _said = panel()
        tick(widget._channel_checkboxes, {0, 1, 2, 3})
        for index in range(20):
            tick(widget._position_checkboxes, {index % 4})
            press(widget)

        entry = widget._entry()
        group = registry._by_viewer[viewer][entry.load_id]
        assert (len(group.refs), len(group.data), len(group.recipes)) == (4, 4, 4)
        assert len(viewer.layers) == 4


class TestALayerTakenOutAndPutBack:
    """A hand-written reorder, in the configuration a user is actually in.

    `viewer.layers.pop(0)` followed by `insert` is how a reorder is written by
    hand. The removal it fires reaches this plugin's own selection listener
    synchronously, and that listener looks at the group, so the layer must not be
    forgotten while it is out.

    The same thing driven against a bare ViewerModel with no widget on it never
    reaches that listener, so the panel is part of what this needs.
    """

    def _reordered(self, panel):
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1, 2})
        press(widget)
        assert len(viewer.layers) == 3
        moved = viewer.layers.pop(0)
        viewer.layers.insert(2, moved)
        return widget, viewer, moved

    def test_and_update_does_not_load_a_second_copy_of_it(self, panel) -> None:
        widget, viewer, moved = self._reordered(panel)

        assert registry.owns(viewer, moved) is True
        assert len(widget._entry().loaded_pairs(viewer)) == 3
        assert not widget._current_plan(), widget._current_plan().summary()
        # A control change, because the button's own state is only refreshed by
        # one, and a reorder is not one.
        tick(widget._channel_checkboxes, {0, 1})
        tick(widget._channel_checkboxes, {0, 1, 2})
        press(widget)

        assert len(viewer.layers) == 3
        assert all(registry.owns(viewer, layer) for layer in viewer.layers)
        check_all(viewer, where="a hand-written reorder")

    def test_a_layer_that_stays_out_is_still_forgotten(self, panel) -> None:
        """Parking is for a layer that comes back, not a second place to be stale."""
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1, 2})
        press(widget)
        entry = widget._entry()

        gone = viewer.layers.pop(0)

        assert registry.owns(viewer, gone) is False
        assert len(entry.loaded_pairs(viewer)) == 2
        check(viewer, entry, where="a layer popped and left out", wanted=widget._wanted_state("eager"))

    def test_the_parking_is_bounded(self, panel) -> None:
        """By staleness rather than by a count.

        A count bounds nothing useful: a generic ND2 has more layers than any
        count worth setting, so one throws away layers on their way back. What
        bounds the parking is that a layer nobody holds is collected and its
        entry reaped at the next look, so sixty adopt-and-delete cycles leave
        nothing parked at all.
        """
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1, 2})
        press(widget)
        group = registry._by_viewer[viewer][widget._entry().load_id]

        for cycle in range(60):
            layer = viewer.add_image(np.zeros((3, 8, 8), np.uint16))
            registry.adopt(viewer, widget._entry().load_id, [layer])
            viewer.layers.remove(layer)
            del layer
            registry.our_layers(viewer)
            if cycle % 10 == 9:
                # napari layers hold cycles, so a refcount alone does not free
                # them and the reaping has nothing to reap until this runs.
                gc.collect()
                registry.our_layers(viewer)

        gc.collect()
        registry.our_layers(viewer)

        assert len(group.released) <= 1, "entries for deleted layers piled up"
        assert len(group.refs) == 3


class TestTheCheckerItself:
    """A checker that cannot fail proves nothing about the code it is pointed at."""

    def test_it_names_a_reference_to_a_layer_that_is_not_there(self, panel, monkeypatch) -> None:
        widget, viewer, _said = panel()
        tick(widget._position_checkboxes, {0})
        tick(widget._channel_checkboxes, {0, 1})
        press(widget)
        entry = widget._entry()
        assert not violations(viewer, entry)
        # Held on purpose. A real napari viewer goes on referring to a removed
        # layer through its Selection, so the stale reference stays alive and
        # the pair really is recorded twice. A bare ViewerModel lets it be
        # collected, which would hide the very thing being checked.
        removed = entry.loaded_pairs(viewer)[(0, 1)]

        # Pruning disabled, which is the state these two invariants exist to catch.
        monkeypatch.setattr(registry, "prune", lambda _viewer, present=None: 0)
        tick(widget._channel_checkboxes, {0})
        press(widget)

        broken = violations(viewer, entry)
        assert any(line.startswith("no-stale-reference") for line in broken), broken
        assert any(line.startswith("one-recipe-per-layer") for line in broken), broken

        # Loading the pair again, with the stale reference still held, records
        # it under two layer objects.
        tick(widget._channel_checkboxes, {0, 1})
        press(widget)

        broken = violations(viewer, entry)
        assert removed not in list(viewer.layers)
        assert any(line.startswith("one-layer-per-pair") for line in broken), broken

    def test_it_reads_the_bookkeeping_before_anything_repairs_it(self) -> None:
        """A diagnostic that mends its subject and then calls it sound is worse than none.

        The registry tidies a group at every look, and the checker's own second
        invariant is a look, so the references have to be read before it runs or
        the stale-reference invariant cannot fire on any state the pruning papers
        over.

        Built without a widget on purpose: the panel's own listener looks at the
        group during a removal, so with one on the viewer there is no moment at
        which the bookkeeping is stale for the checker to see.
        """
        from napari_nd2_loader._files import Recipe, FileEntry, Selection, for_viewer
        from napari_nd2_loader._registry import METADATA_KEY, LayerRecord, new_load_id

        viewer = ViewerModel()
        load_id = new_load_id()
        layers = [
            viewer.add_image(
                np.zeros((4, 4), np.uint16),
                name=f"L{index}",
                metadata={
                    METADATA_KEY: LayerRecord(load_id, "/data/a.nd2", 0, index, "pixel").as_dict(),
                },
            )
            for index in range(2)
        ]
        registry.register(viewer, load_id, layers)
        for index, layer in enumerate(layers):
            registry.note_recipe(viewer, layer, Recipe(0, index, "eager", ("off",), "pixel", (4, 4)))
        entry = for_viewer(viewer).add("/data/a.nd2", {}, Selection(channels=(0, 1)), load_id, viewer=viewer)
        assert isinstance(entry, FileEntry)
        assert not violations(viewer, entry)

        # Removed with nothing on the viewer that would look, so the group is
        # stale at the moment the checker is asked.
        held = layers[0]
        viewer.layers.remove(held)

        broken = violations(viewer, entry)
        assert any(line.startswith("no-stale-reference") for line in broken), broken
        assert any(line.startswith("one-recipe-per-layer") for line in broken), broken

    def test_it_names_a_group_the_file_list_cannot_reach(self, panel) -> None:
        widget, viewer, _said = panel()
        tick(widget._position_checkboxes, {0})
        tick(widget._channel_checkboxes, {0, 1})
        press(widget)
        assert not orphans(viewer)

        for_viewer(viewer).remove(widget._entry())

        assert len(orphans(viewer)) == 2


class TestASecondOpenOfTheSamePath:
    """One row is one load group, so nothing this plugin loaded is unreachable."""

    def test_it_makes_a_second_row_and_orphans_nothing(self, panel) -> None:
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        first = widget._entry()

        widget._open_typed_path()

        listing = for_viewer(viewer)
        assert len(listing) == 2
        assert listing.entries()[0] is first
        assert listing.current is not first
        assert [listing.label(entry) for entry in listing.entries()] == ["sample.nd2 (1)", "sample.nd2 (2)"]
        assert not orphans(viewer)
        check_all(viewer, where="a second Open of the same path")

    def test_each_row_keeps_its_own_selection_and_its_own_layers(self, panel) -> None:
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        first = widget._entry()
        first_layers = first.layers(viewer)

        widget._open_typed_path()
        second = widget._entry()
        select(widget, {0}, {0, 1, 2, 3, 4})
        press(widget)

        assert first.selection.channels == (0, 1), "the older row was not touched"
        assert len(second.layers(viewer)) == 5
        assert first.layers(viewer) == first_layers
        check_all(viewer, where="an update driven from the second row")

    def test_the_older_rows_x_takes_its_own_layers_and_no_others(self, panel, monkeypatch) -> None:
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        first = widget._entry()
        widget._open_typed_path()
        second = widget._entry()
        # Two from the first open and the four the default of a second open asks for.
        assert len(viewer.layers) == 6

        yes = widget_module.QMessageBox.StandardButton.Yes
        monkeypatch.setattr(widget_module.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
        widget._forget_entry(first)

        assert len(for_viewer(viewer)) == 1
        assert sorted(second.loaded_pairs(viewer)) == [(0, 1), (0, 3), (0, 4), (0, 6)]
        assert len(viewer.layers) == 4, "only the first row's own two went"
        check_all(viewer, where="removing the first of two rows")

    def test_removing_the_other_row_leaves_the_typed_draft_alone(self, panel, monkeypatch, tmp_path) -> None:
        """Which row is on screen is decided by identity, and it has to be.

        Both rows carry the same path, so comparing the path calls every one of
        them the row being shown, and removing the other one re-describes the
        panel from a row nobody switched to. A path typed into the field and not
        yet opened is written through to nothing, so it is what that loses.
        """
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        first = widget._entry()
        widget._open_typed_path()
        second = widget._entry()
        widget._show_entry(first)
        draft = str(tmp_path / "something_else_entirely.nd2")
        widget._file_edit.setText(draft)

        yes = widget_module.QMessageBox.StandardButton.Yes
        monkeypatch.setattr(widget_module.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
        widget._forget_entry(second)

        assert widget._file_edit.text() == draft, "the draft path was overwritten"
        assert len(for_viewer(viewer)) == 1

    def test_the_ticks_of_the_row_being_left_are_kept(self, panel) -> None:
        """Switching away and back shows the same panel, without pressing Update.

        The save happens when a row is left, because a label that writes puts the
        panel's transient state into whichever row it happens to find.
        """
        widget, _viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        first = widget._entry()
        widget._open_typed_path()
        second = widget._entry()

        tick(widget._channel_checkboxes, {0, 1, 2, 3})
        widget._show_entry(first)
        widget._show_entry(second)

        assert set(widget._entry().selection.channels) == {0, 1, 2, 3}
        assert tuple(sorted(first.selection.channels)) == (0, 1)

    def test_removing_a_row_above_the_one_on_screen_keeps_the_one_on_screen(self, panel, monkeypatch) -> None:
        """Three rows on one path, the panel showing the second, the first taken away.

        The index of the shown row moves down by one, and clamping the index only
        corrects that when the shown row was last, so with two rows it lands right
        by accident and with three it does not.
        """
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        widget._open_typed_path()
        second = widget._entry()
        widget._open_typed_path()
        listing = for_viewer(viewer)
        assert len(listing) == 3
        widget._show_entry(second)
        assert listing.current is second

        yes = widget_module.QMessageBox.StandardButton.Yes
        monkeypatch.setattr(widget_module.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
        widget._forget_entry(listing.entries()[0])

        assert listing.current is second, "the panel is describing a row nobody chose"
        assert widget._entry() is second

    def test_a_second_drop_draws_both_rows(self, panel) -> None:
        """The whole path, prefill included, because that is what redraws the list.

        Driving the seal without the prefill leaves the panel showing one row for
        two entries, and the panel and the model then disagree about which row
        Update acts on. The bridge calls prefill after every seal, so the state
        that matters is the one after it.
        """
        from qtpy.QtWidgets import QPushButton

        from napari_nd2_loader._reader import _collector, reader_function
        from napari_nd2_loader._registry import tickets

        if not SAMPLE.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")
        # The reader opens the file with the real nd2 module, which the panel's
        # stand-in does not reach, so this one needs a real ND2.
        widget, viewer, _said = panel()
        path = str(SAMPLE)

        def drop():
            collected: list = []
            token = _collector.set(collected)
            try:
                layers = reader_function(path)
            finally:
                _collector.reset(token)
            for result in collected:
                tickets.open(viewer, result.load_id, result.path, result.snapshot, result.data_objects)
            for data, meta, _kind in layers:
                tickets.offer(viewer, viewer.add_image(data, **meta))
            widget.prefill(collected[0].snapshot)

        drop()
        drop()

        listing = for_viewer(viewer)
        names = [listing.label(entry) for entry in listing.entries()]
        assert names == [f"{SAMPLE.name} (1)", f"{SAMPLE.name} (2)"], names
        buttons = [
            row.widget().findChildren(QPushButton)[0]
            for row in (widget._file_rows_layout.itemAt(i) for i in range(widget._file_rows_layout.count()))
            if row.widget() is not None
        ]
        # full_text, not text: the button shows what fits the width the layout
        # gave it, which in a panel nobody has shown depends on the platform's
        # font. The name it carries is the row's label either way.
        assert all(isinstance(button, _ElidingButton) for button in buttons), buttons
        drawn = [button.full_text() for button in buttons]
        assert drawn == names, drawn
        assert widget._entry() is listing.entries()[-1], "the panel shows the row it just drew as current"
        assert not orphans(viewer)
        check_all(viewer, where="a second drop of one path")

    def test_a_row_whose_layers_were_all_deleted_takes_the_new_load(self, panel) -> None:
        """An empty row beside a full one for the same file is clutter, not information."""
        widget, viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        entry = widget._entry()
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)

        widget._open_typed_path()

        assert len(for_viewer(viewer)) == 1
        assert widget._entry() is entry
        check_all(viewer, where="reopening a file whose layers were deleted")


class TestALoadThroughOpenIsAnApplyLikeAnyOther:
    """Open records a recipe for every layer it adds, like the reader and like Update."""

    def test_it_does_not_then_offer_to_reload_what_it_just_built(self, panel) -> None:
        """Every layer Open adds records the pair it was built from, and the empty plan is the consequence.

        The resample is what makes this the shape that needs a recipe: without one
        the layer is rebuilt, so an Open WITH a resample comes out of the press
        already offering to redo it. A resample change over a recipe-less load is
        not the case to test, because the no-recipe rule catches that one on its own.
        """
        widget, viewer, _said = panel()
        widget._memory_eager_radio.setChecked(True)
        widget._resample_iso_radio.setChecked(True)

        widget._open_typed_path()

        entry = widget._entry()
        assert entry.loaded_pairs(viewer), "Open loaded nothing"
        for pair, layer in entry.loaded_pairs(viewer).items():
            recipe = registry.recipe_of(viewer, layer)
            assert recipe is not None, f"{pair} was loaded with no recipe"
            assert (recipe.position, recipe.channel) == pair
        check_all(viewer, where="a load through Open")
        plan = widget._current_plan()
        assert not plan, plan.summary()


class TestThePreviewNeverDescribesAGroupThatHasGone:
    def test_a_load_through_open_refreshes_it(self, panel) -> None:
        widget, _viewer, _said = panel()
        select(widget, {0, 2}, {0, 1, 2, 3})
        press(widget)
        select(widget, {0, 2, 4}, {0, 1, 2, 3})
        assert "to add" in widget._update_preview_label.text()

        widget._open_typed_path()

        assert not widget._update_button.isEnabled()
        assert "already matches" in widget._update_preview_label.text()

    def test_an_update_that_finds_nothing_to_do_refreshes_it(self, panel) -> None:
        """A label describing work that has gone must not survive the press."""
        widget, _viewer, _said = panel()
        select(widget, {0}, {0, 1})
        press(widget)
        # A difference the label knows about, undone behind its back.
        select(widget, {0}, {0, 1, 2})
        widget._entry().selection = widget._selection_now()
        select(widget, {0}, {0, 1})
        widget._update_preview_label.setText("2 to add, 6 to remove.")
        widget._update_button.setEnabled(True)

        widget._update_button.click()

        assert not widget._update_button.isEnabled()
        assert "already matches" in widget._update_preview_label.text()
