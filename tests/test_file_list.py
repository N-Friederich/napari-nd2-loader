"""The open-file list and the Update difference, driven without a window.

Everything here is the model half, and it is Qt-free on purpose. Every decision
Update makes is a pure function of what is loaded and what is selected, so it can
be checked without a viewer window, an event loop or a file.
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest
from napari.layers import Image
from napari.components import ViewerModel

from napari_nd2_loader import _files
from napari_nd2_loader._files import (
    Recipe,
    FileEntry,
    Selection,
    UpdatePlan,
    is_lazy,
    user_rows,
    for_viewer,
    load_order,
    plan_update,
    insertion_index,
    normalise_resample,
)
from napari_nd2_loader._registry import METADATA_KEY, LayerRecord, registry, new_load_id


@pytest.fixture(autouse=True)
def _clean():
    _files.reset_for_testing()
    yield
    _files.reset_for_testing()


def _loaded(viewer, path="/data/a.nd2", pairs=((0, 0), (0, 1)), lazy=False, units="pixel"):
    """A file entry whose layers really are in the viewer, claimed by identity."""
    import dask.array as da

    load_id = new_load_id()
    built = {}
    # Added the way a real load adds them: descending, so (0, 0) ends up at the
    # top of the layer list. Returned in the order the caller asked for, so a
    # test that says pairs=((0, 0), (0, 2)) still gets channel 0 as layers[0].
    for position, channel in load_order(pairs):
        data = da.zeros((4, 6), chunks=(2, 6)) if lazy else np.zeros((4, 6), np.uint16)
        layer = viewer.add_image(
            data,
            name=f"a_p{position}_c{channel}",
            metadata={
                METADATA_KEY: LayerRecord(
                    load_id=load_id,
                    source_path=path,
                    position_index=position,
                    channel_index=channel,
                    coordinate_mode=units,
                ).as_dict()
            },
        )
        built[(position, channel)] = layer
    layers = [built[pair] for pair in pairs]
    registry.register(viewer, load_id, [built[pair] for pair in load_order(pairs)], snapshot={"path": path})
    # A recipe apiece, because every successful apply writes one and a layer
    # without one is a state of its own with its own tests. Building layers that
    # carry no recipe here would make every difference in this file a test of
    # the no-recipe rule instead of the rule it is named for.
    for (position, channel), layer in built.items():
        registry.note_recipe(
            viewer,
            layer,
            Recipe(
                position=position,
                channel=channel,
                strategy="lazy" if lazy else "eager",
                resample=("off",),
                coordinate_mode=units,
                shape=(4, 6),
            ),
        )

    entry = for_viewer(viewer).add(
        path,
        {"path": path},
        Selection(positions=tuple(sorted({p for p, _ in pairs})), channels=tuple(sorted({c for _, c in pairs}))),
        load_id,
    )
    return entry, layers


def _rows(viewer) -> list[str]:
    """What the user reads in the layer list, top row first."""
    return [layer.name for layer in user_rows(viewer)]


def _place(viewer, entry, pair, name):
    """Put a new layer for ``pair`` where ``insertion_index`` says it belongs."""
    layer = Image(np.zeros((4, 6), np.uint16), name=name)
    index = insertion_index(viewer, entry, pair)
    if index is None:
        viewer.layers.append(layer)
    else:
        viewer.layers.insert(index, layer)
    return layer


class TestTheListItself:
    def test_it_belongs_to_the_viewer_and_not_to_the_widget(self) -> None:
        """So closing and reopening the dock does not lose every open file."""
        viewer, other = ViewerModel(), ViewerModel()

        first = for_viewer(viewer)
        first.add("/data/a.nd2", {}, Selection(channels=(0,)), None)

        assert for_viewer(viewer) is first
        assert len(for_viewer(viewer)) == 1
        assert len(for_viewer(other)) == 0, "and a second viewer keeps its own"

    def test_it_dies_with_the_viewer(self) -> None:
        viewer = ViewerModel()
        for_viewer(viewer).add("/data/a.nd2", {}, Selection(), None)
        assert _files.tracked_viewer_count() == 1

        ref = weakref.ref(viewer)
        del viewer
        gc.collect()
        gc.collect()

        assert ref() is None

    def test_the_same_path_opened_twice_is_two_rows(self) -> None:
        """One row is one load group, because a second open is a second set of layers.

        A single row would point at whichever group is newest, and the older
        group's layers would sit in the viewer with no row able to update them,
        rescale them or take them away.
        """
        viewer = ViewerModel()
        listing = for_viewer(viewer)

        first = listing.add("/data/a.nd2", {}, Selection(channels=(0,)), "one")
        again = listing.add("/data/a.nd2", {}, Selection(channels=(0, 1)), "two")

        assert len(listing) == 2
        assert again is not first
        assert (first.load_id, again.load_id) == ("one", "two")
        assert (first.selection.channels, again.selection.channels) == ((0,), (0, 1))
        assert listing.current is again, "the newest open is the one the panel shows"

    def test_two_rows_of_one_file_are_told_apart_and_one_is_not(self) -> None:
        """And an occurrence number is never reused, so removing the first row
        does not turn the second into the first."""
        viewer = ViewerModel()
        listing = for_viewer(viewer)

        only = listing.add("/data/a.nd2", {}, Selection(), "one")
        assert listing.label(only) == "a.nd2", "a number nobody needs is a question nobody asked"

        second = listing.add("/data/a.nd2", {}, Selection(), "two")
        assert (listing.label(only), listing.label(second)) == ("a.nd2 (1)", "a.nd2 (2)")

        listing.remove(only)
        assert listing.label(second) == "a.nd2", "and the number goes when there is nothing to tell it from"

        third = listing.add("/data/a.nd2", {}, Selection(), "three")
        assert (second.occurrence, third.occurrence) == (2, 3)
        assert (listing.label(second), listing.label(third)) == ("a.nd2 (2)", "a.nd2 (3)")

    def test_the_same_load_id_again_is_the_same_row(self) -> None:
        viewer = ViewerModel()
        listing = for_viewer(viewer)

        first = listing.add("/data/a.nd2", {}, Selection(channels=(0,)), "one")
        again = listing.add("/data/a.nd2", {}, Selection(channels=(2,)), "one")

        assert again is first
        assert len(listing) == 1
        assert first.selection.channels == (2,)

    def test_a_row_holding_nothing_takes_the_new_load(self) -> None:
        """An empty row beside a full one for the same file is clutter."""
        viewer = ViewerModel()
        entry, layers = _loaded(viewer)
        for layer in layers:
            viewer.layers.remove(layer)
        assert not entry.is_loaded(viewer)

        listing = for_viewer(viewer)
        again = listing.add(entry.path, {"path": entry.path}, Selection(channels=(1,)), "reopened", viewer=viewer)

        assert again is entry
        assert len(listing) == 1
        assert entry.load_id == "reopened"

    def test_a_row_still_holding_layers_does_not(self) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer)
        listing = for_viewer(viewer)

        again = listing.add(entry.path, {"path": entry.path}, Selection(channels=(1,)), "reopened", viewer=viewer)

        assert again is not entry
        assert len(listing) == 2
        assert entry.load_id != "reopened", "the first row keeps its own layers"

    def test_selecting_an_entry_loads_nothing(self) -> None:
        """Switching entries changes what is shown and never what is loaded."""
        viewer = ViewerModel()
        _entry, _layers = _loaded(viewer)
        before = list(viewer.layers)
        other = for_viewer(viewer).add("/data/b.nd2", {}, Selection(channels=(0,)), None)

        for_viewer(viewer).select(other)

        assert for_viewer(viewer).current is other
        assert list(viewer.layers) == before, "no layer added, removed or reordered"


class TestAnEntryKnowsItsLayersByIdentity:
    def test_it_finds_them_through_the_registry(self) -> None:
        viewer = ViewerModel()
        entry, layers = _loaded(viewer)

        assert entry.layers(viewer) == list(viewer.layers), "ours, in viewer order"
        assert sorted(id(layer) for layer in entry.layers(viewer)) == sorted(id(layer) for layer in layers)
        assert entry.is_loaded(viewer)

    def test_a_foreign_layer_carrying_the_load_id_is_not_its_own(self) -> None:
        """Metadata correlates and never authenticates."""
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer)
        forged = viewer.add_image(
            np.zeros((4, 6), np.uint16),
            metadata={
                METADATA_KEY: {
                    "load_id": entry.load_id,
                    "source_path": entry.path,
                    "position_index": 0,
                    "channel_index": 9,
                    "coordinate_mode": "pixel",
                }
            },
        )

        assert forged not in entry.layers(viewer)
        assert (0, 9) not in entry.loaded_pairs(viewer)

    def test_an_entry_whose_layers_were_deleted_stays_in_the_list(self) -> None:
        """And says it is not loaded. Dropping it would lose the selection,
        which is the thing the list exists to keep."""
        viewer = ViewerModel()
        entry, layers = _loaded(viewer)
        for layer in layers:
            viewer.layers.remove(layer)

        assert len(for_viewer(viewer)) == 1
        assert entry.is_loaded(viewer) is False
        assert entry.selection.channels == (0, 1), "the selection survived"


class TestTheUpdateDifference:
    def test_nothing_selected_blocks_it_with_a_reason(self) -> None:
        viewer = ViewerModel()
        entry = FileEntry("/data/a.nd2", {}, Selection(positions=(), channels=(0,)))

        plan = plan_update(entry, viewer, lazy_wanted=True)

        assert plan.blocked
        assert "position" in plan.blocked
        assert not plan
        assert plan.summary() == plan.blocked, "the reason is what the label under the button shows"

    @pytest.mark.parametrize("lazy", [False, True])
    def test_a_matching_viewer_leaves_nothing_to_do(self, lazy) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, lazy=lazy)

        plan = plan_update(entry, viewer, lazy_wanted=lazy)

        assert not plan
        assert plan.replace == (), "the strategy already matches, so nothing is swapped"
        assert "already matches" in plan.summary()

    def test_a_deselected_channel_is_removed_and_the_rest_untouched(self) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=((0, 0), (0, 1)))
        entry.selection = Selection(positions=(0,), channels=(0,))

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.remove == ((0, 1),)
        assert plan.keep == ((0, 0),)
        assert plan.add == ()
        assert plan.replace == ()
        assert "1 untouched" in plan.summary()

    def test_a_newly_selected_channel_is_added_and_the_rest_untouched(self) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=((0, 0),))
        entry.selection = Selection(positions=(0,), channels=(0, 1))

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.add == ((0, 1),)
        assert plan.keep == ((0, 0),)
        assert plan.remove == ()

    def test_a_strategy_change_swaps_data_and_keeps_the_layers(self) -> None:
        """The layer objects stay, so everything a user set on them survives."""
        viewer = ViewerModel()
        entry, layers = _loaded(viewer, pairs=((0, 0), (0, 1)), lazy=True)
        assert all(is_lazy(layer) for layer in layers)

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.replace == ((0, 0), (0, 1))
        assert plan.keep == ()
        assert plan.add == () and plan.remove == ()
        assert "reload in place" in plan.summary()

    def test_a_units_change_is_reported(self) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, units="pixel")
        entry.selection = Selection(positions=(0,), channels=(0, 1), units="physical")

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.coordinates_change is True
        assert "rescale without reloading" in plan.summary()
        assert plan.coordinates_change
        assert not plan.replace, "the pixels are the same pixels, only the geometry moves"

    def test_add_remove_and_swap_at_once(self) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=((0, 0), (0, 1)), lazy=True)
        entry.selection = Selection(positions=(0,), channels=(1, 2))

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.add == ((0, 2),)
        assert plan.remove == ((0, 0),)
        assert plan.replace == ((0, 1),)
        summary = plan.summary()
        assert "1 to add" in summary and "1 to remove" in summary and "1 to reload in place" in summary

    def test_the_plan_never_mentions_a_foreign_layer(self) -> None:
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=((0, 0),))
        viewer.add_image(np.zeros((4, 6), np.uint16), name="someone elses")

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert not plan, plan.summary()


class TestWhereANewLayerGoes:
    """Order, asserted as the user reads it rather than as the list holds it.

    ``viewer.layers`` is bottom first and napari's panel shows it reversed, so a
    test that asserts ``list(viewer.layers)`` pins the picture upside down and
    passes while the user is looking at the wrong thing. Every assertion here
    goes through ``user_rows``.
    """

    @pytest.mark.parametrize(
        ("pairs", "expected"),
        [
            (((0, 0), (0, 1), (0, 2)), ["a_p0_c0", "a_p0_c1", "a_p0_c2"]),
            (((0, 0), (0, 1), (1, 0), (1, 1)), ["a_p0_c0", "a_p0_c1", "a_p1_c0", "a_p1_c1"]),
        ],
        ids=["one position", "positions group, channels run inside them"],
    )
    def test_a_fresh_load_reads_in_channel_order(self, pairs, expected) -> None:
        viewer = ViewerModel()
        _loaded(viewer, pairs=pairs)

        assert _rows(viewer) == expected

    @pytest.mark.parametrize(
        ("pairs", "pair", "expected"),
        [
            (((0, 0), (0, 2)), (0, 1), ["a_p0_c0", "a_p0_c1", "a_p0_c2"]),
            (((0, 0), (0, 1)), (0, 5), ["a_p0_c0", "a_p0_c1", "a_p0_c5"]),
            (((0, 1), (0, 2)), (0, 0), ["a_p0_c0", "a_p0_c1", "a_p0_c2"]),
            (((0, 0), (1, 0), (1, 2)), (1, 1), ["a_p0_c0", "a_p1_c0", "a_p1_c1", "a_p1_c2"]),
        ],
        ids=["between its neighbours", "bottom of its group", "top of its group", "a later position"],
    )
    def test_a_channel_added_back_lands_in_its_place(self, pairs, pair, expected) -> None:
        """In its place within its own group, wherever a plain add_image would have
        dropped it."""
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=pairs)

        _place(viewer, entry, pair, f"a_p{pair[0]}_c{pair[1]}")

        assert _rows(viewer) == expected

    def test_a_foreign_layer_between_ours_does_not_shift_the_result(self) -> None:
        """Anything already in the viewer must not be counted, or moved."""
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=((0, 0), (0, 2)))
        viewer.layers.insert(1, Image(np.zeros((4, 6), np.uint16), name="someone elses"))

        _place(viewer, entry, (0, 1), "a_p0_c1")

        rows = _rows(viewer)
        assert rows.index("a_p0_c0") < rows.index("a_p0_c1") < rows.index("a_p0_c2")
        assert "someone elses" in rows, "theirs is still there"

    def test_a_hand_reordered_group_is_not_re_sorted(self) -> None:
        """Their arrangement is theirs. The new layer joins it, nothing moves."""
        viewer = ViewerModel()
        entry, _layers = _loaded(viewer, pairs=((0, 0), (0, 2)))
        assert _rows(viewer) == ["a_p0_c0", "a_p0_c2"]
        viewer.layers.move(1, 0)
        assert _rows(viewer) == ["a_p0_c2", "a_p0_c0"], "the user dragged channel 0 down"

        _place(viewer, entry, (0, 1), "a_p0_c1")

        rows = _rows(viewer)
        assert rows[:2] == ["a_p0_c2", "a_p0_c0"], "nothing of theirs was re-sorted"
        assert rows[2] == "a_p0_c1", "beside the neighbour it belongs after"

    def test_an_empty_group_says_it_does_not_know(self) -> None:
        viewer = ViewerModel()
        entry = FileEntry("/data/a.nd2", {}, Selection())

        assert insertion_index(viewer, entry, (0, 0)) is None

        # A viewer the registry has never seen holds none of the group either,
        # so a loaded entry is an empty group there too.
        loaded, _layers = _loaded(viewer, pairs=((0, 0),))

        class Unregistered:
            pass

        assert insertion_index(Unregistered(), loaded, (0, 1)) is None


class TestThePlanIsPure:
    def test_it_touches_no_layer(self) -> None:
        viewer = ViewerModel()
        entry, layers = _loaded(viewer, pairs=((0, 0), (0, 1)))
        entry.selection = Selection(positions=(0,), channels=(2,))
        before = [(layer.name, layer.data.shape) for layer in layers]
        order_before = list(viewer.layers)

        plan_update(entry, viewer, lazy_wanted=True)
        plan_update(entry, viewer, lazy_wanted=False)

        assert list(viewer.layers) == order_before
        assert [(layer.name, layer.data.shape) for layer in layers] == before

    def test_an_empty_plan_is_falsey_and_a_real_one_is_not(self) -> None:
        assert not UpdatePlan()
        assert UpdatePlan(add=((0, 0),))
        assert UpdatePlan(transform=((0, 0),))
        assert not UpdatePlan(keep=((0, 0),)), "keeping is not changing"
        assert UpdatePlan(transform=((0, 0),)), "moving the geometry is changing"
        assert not UpdatePlan(conflict=((0, 0),)), "refusing to touch something is not changing it"


class TestTheRestOfTheModelSurface:
    """The parts of the model the widget calls, driven here rather than through it.

    A model with an undriven half is a model whose second half is a guess.
    """

    def test_the_list_is_iterable_and_copies_on_read(self) -> None:
        """So removing while iterating cannot skip an entry."""
        viewer = ViewerModel()
        listing = for_viewer(viewer)
        first = listing.add("/data/a.nd2", {}, Selection(), None)
        listing.add("/data/b.nd2", {}, Selection(), None)

        assert [entry.name for entry in listing] == ["a.nd2", "b.nd2"]
        copied = listing.entries()
        copied.remove(first)
        assert len(listing) == 2, "entries() hands out a copy"

    def test_removing_an_entry_leaves_the_others_and_moves_current(self) -> None:
        viewer = ViewerModel()
        listing = for_viewer(viewer)
        first = listing.add("/data/a.nd2", {}, Selection(), None)
        second = listing.add("/data/b.nd2", {}, Selection(), None)

        assert listing.remove(second) is True
        assert listing.entries() == [first]
        assert listing.current is first
        assert listing.remove(second) is False, "removing it twice is not an error"

        listing.remove(first)
        assert listing.current is None, "and the last one out leaves no current"
        assert len(listing) == 0

    def test_selecting_something_not_in_the_list_changes_nothing(self) -> None:
        viewer = ViewerModel()
        listing = for_viewer(viewer)
        mine = listing.add("/data/a.nd2", {}, Selection(), None)

        assert listing.select(FileEntry("/elsewhere.nd2", {}, Selection())) is False
        assert listing.current is mine

    @pytest.mark.parametrize(
        "metadata",
        [
            {},
            {METADATA_KEY: {"position_index": "not a number", "channel_index": 0}},
        ],
        ids=["no record", "an unusable index"],
    )
    def test_a_layer_with_no_record_is_not_a_pair(self, metadata) -> None:
        """Ours by identity, but carrying nothing that says which pair it is."""
        viewer = ViewerModel()
        entry, layers = _loaded(viewer, pairs=((0, 0),))
        layers[0].metadata = metadata

        assert entry.loaded_pairs(viewer) == {}
        assert entry.layers(viewer) == layers, "still ours, just undescribed"

    def test_an_entry_with_no_group_has_no_layers(self) -> None:
        viewer = ViewerModel()
        entry = FileEntry("/data/a.nd2", {}, Selection(), load_id=None)

        assert entry.layers(viewer) == []
        assert entry.is_loaded(viewer) is False

    def test_a_viewer_that_cannot_key_a_weak_mapping_still_gets_a_list(self) -> None:
        """A guard rather than an expected path, and it must not raise."""

        class Unhashable:
            __hash__ = None

        listing = for_viewer(Unhashable())

        assert len(listing) == 0
        listing.add("/data/a.nd2", {}, Selection(), None)
        assert len(listing) == 1


class TestNormaliseResampleFollowsTheResolvedStrategy:
    """A load that RESOLVES lazy is not resampled, whatever the Memory radio says.

    Auto is a question, not an answer. Read as one, an Auto selection that
    resolves lazy normalises to the resample it was asked for and the recipe
    records an interpolation the layer never had. The panel cannot produce that
    state, because asking for a resample under Auto resolves eager, but the rule
    belongs to the function rather than to the one caller that happens to be
    safe.
    """

    def test_a_resolved_lazy_load_is_never_resampled(self) -> None:
        asked = Selection(memory="auto", resample="isotropic", interpolation="Linear")

        assert normalise_resample(asked, strategy="lazy") == ("off",)
        assert normalise_resample(asked, strategy="eager") == ("isotropic", "Linear")

        # With nothing resolved, which is the path that has no widget to ask, the
        # Memory radio answers instead.
        assert normalise_resample(Selection(memory="lazy", resample="isotropic")) == ("off",)
        assert normalise_resample(Selection(memory="eager", resample="isotropic")) == ("isotropic", "Linear")

    def test_a_custom_target_equal_to_the_file_is_off(self) -> None:
        asked = Selection(memory="eager", resample="custom", targets=(3, 8, 8))

        assert normalise_resample(asked, (3, 8, 8), strategy="eager") == ("off",)
        assert normalise_resample(asked, (4, 8, 8), strategy="eager") == ("custom", (3, 8, 8), "Linear")

    def test_a_setting_that_produces_the_files_own_shape_is_off(self) -> None:
        """The targets are always three axes and the file's shape need not be.

        A timelapse with no Z has a per-layer shape of (T, Y, X), which the three
        spin boxes match for no value at all, so the caller's own answer for what
        the settings will build is the only exact one there is. Reached by an
        isotropic request on a file that already is one as much as by Custom.
        """
        asked = Selection(memory="eager", resample="custom", targets=(1, 8, 8))

        assert normalise_resample(asked, (5, 8, 8), strategy="eager", produced=(5, 8, 8)) == ("off",)
        assert normalise_resample(asked, (5, 8, 8), strategy="eager") == ("custom", (1, 8, 8), "Linear")
        assert normalise_resample(asked, (5, 8, 8), strategy="eager", produced=(5, 4, 4)) == (
            "custom",
            (1, 8, 8),
            "Linear",
        )

        isotropic = Selection(memory="eager", resample="isotropic", interpolation="Linear")
        assert normalise_resample(isotropic, (3, 8, 8), strategy="eager", produced=(3, 8, 8)) == ("off",)
        assert normalise_resample(isotropic, (3, 8, 8), strategy="eager", produced=(6, 8, 8)) == ("isotropic", "Linear")
