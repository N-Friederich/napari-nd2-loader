"""How this plugin's layers are shown: the colour rule, the base of a composite, the gallery.

Three things, each pinned where a plausible implementation would silently show
wrong data:

* the colour rule as a pure function, against standard fluorescence cases and the
  three test files;
* the base of a composite, against a real ``ViewerModel``: only recorded
  blendings move, a hidden base hands over to the next visible layer, a wiped
  record is left alone;
* the gallery: its chunking pinned to napari's own ``GridCanvas``, and its
  state machine on the same ``ViewerModel``.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from napari.components import ViewerModel
from napari.components.grid import GridCanvas

from napari_nd2_loader import _files, _display
from napari_nd2_loader._core import (
    BASE_BLENDING,
    STACK_BLENDING,
    colour_notes,
    display_defaults,
    channel_colormaps,
    is_transmitted_light,
)
from napari_nd2_loader._files import Recipe, Selection, for_viewer, load_order, plan_update
from napari_nd2_loader._registry import METADATA_KEY, LayerRecord, registry, new_load_id


@pytest.fixture(autouse=True)
def _clean():
    _files.reset_for_testing()
    _display.reset_for_testing()
    yield
    _files.reset_for_testing()
    _display.reset_for_testing()


# --- colours ------------------------------------------------------------------


class TestTheColourRule:
    @pytest.mark.parametrize(
        ("names", "emission", "expected"),
        [
            (["mCherry", "Cy5"], [600, 700], ["magenta", "cyan"]),
            (["DAPI", "GFP", "mCherry", "Cy5"], [460, 509, 600, 700], ["blue", "green", "magenta", "yellow"]),
            (["DAPI", "mCherry", "Cy5"], [460, 600, 700], ["blue", "magenta", "yellow"]),
            (["GFP", "Cy5"], [509, 700], ["green", "magenta"]),
            (["DAPI", "GFP", "Cy5"], [460, 509, 700], ["blue", "green", "magenta"]),
        ],
        ids=["mCherry+Cy5", "DAPI+GFP+mCherry+Cy5", "DAPI+mCherry+Cy5", "GFP+Cy5", "DAPI+GFP+Cy5"],
    )
    def test_the_owners_cases(self, names, emission, expected) -> None:
        assert channel_colormaps(names, emission) == expected

    def test_the_three_test_files(self) -> None:
        """Emission and colour metadata read from representative ND2 files."""
        header = (["PSM_GFP", "Jonas_DIC"], [520.0, None], [(0, 255, 0), (255, 255, 255)])
        panpol = (["DAPI", "RFP"], [460.0, 632.0], [(0, 102, 255), (255, 34, 0)])
        staining = (
            ["Black", "mCherry", "Black", "Cy5"],
            [1.0, 600.0, 1.0, 700.0],
            [(0, 0, 0), (255, 170, 0), (0, 0, 0), (207, 0, 0)],
        )
        assert channel_colormaps(*header) == ["green", "gray"], "a fluorescence channel beside DIC keeps its hue"
        assert channel_colormaps(*panpol) == ["blue", "magenta"]
        assert channel_colormaps(*staining) == ["gray", "magenta", "gray", "cyan"], "Black is gray and takes no hue"

    def test_colour_depends_on_the_channel_index_and_never_on_which_are_loaded(self) -> None:
        """Update adds a channel back in its own colour, whatever else is ticked."""
        names, emission = ["Black", "mCherry", "Black", "Cy5"], [1.0, 600.0, 1.0, 700.0]
        maps = channel_colormaps(names, emission)
        for loaded in ((1, 3), (3,), (1,), (0, 1, 2, 3), (3, 1)):
            for index in loaded:
                assert display_defaults(maps, index, base=False)["colormap"] == maps[index]

    def test_channel_order_in_the_file_does_not_move_a_visible_probe(self) -> None:
        """Cy5 listed first still yields to mCherry: placement is by wavelength."""
        assert channel_colormaps(["Cy5", "mCherry"], [700, 600]) == ["cyan", "magenta"]

    def test_a_far_red_channel_picks_by_distance(self) -> None:
        """Far-red channels pick largest minimum distance to the hues in use, then the sum, then cyan."""
        # blue and magenta in use: cyan is 60 from both, yellow is 180 from blue.
        assert channel_colormaps(["DAPI", "mCherry", "Cy5"], [460, 600, 700])[2] == "yellow"
        # green and magenta in use: cyan 60/120, yellow 60/120: tie on both, cyan first.
        assert channel_colormaps(["GFP", "mCherry", "Cy5"], [509, 600, 700])[2] == "cyan"
        # everything taken: gray.
        names = ["a", "b", "c", "d", "e", "Cy5"]
        assert channel_colormaps(names, [460, 490, 509, 600, 700, 750]) == [
            "blue",
            "cyan",
            "green",
            "magenta",
            "yellow",
            "gray",
        ]

    def test_cfp_is_cyan(self) -> None:
        """CFP (475 nm) and mTurquoise (474 nm) sit in cyan; the blue/cyan bound is 470 nm."""
        assert channel_colormaps(["CFP", "YFP"], [475, 527]) == ["cyan", "green"]
        assert channel_colormaps(["mTurquoise", "mVenus"], [474, 528]) == ["cyan", "green"]
        assert channel_colormaps(["DAPI", "CFP"], [461, 475]) == ["blue", "cyan"]
        assert colour_notes(["CFP", "YFP"], [475, 527]) == []

    def test_two_channels_of_one_name_are_told_apart_in_the_note(self) -> None:
        assert colour_notes(["DAPI", "DAPI"], [461, 461]) == ["DAPI [C1] is shown in cyan because blue was taken"]

    def test_a_one_channel_file_is_gray(self) -> None:
        assert channel_colormaps(["GFP"], [509]) == ["gray"]

    def test_no_wavelengths_at_all_is_the_fallback_cycle(self) -> None:
        assert channel_colormaps(list("abcdef"), [None] * 6) == ["green", "magenta", "blue", "cyan", "yellow", "gray"]

    def test_a_sentinel_wavelength_is_no_wavelength(self) -> None:
        """1.0 nm is NIS-Elements' no-probe value; 20000 is nobody's emission."""
        assert channel_colormaps(["x", "y", "z"], [1.0, 20000.0, 509]) == ["magenta", "blue", "green"]

    @pytest.mark.parametrize(
        ("name", "emission", "color", "expected"),
        [
            ("Jonas_DIC", None, (255, 255, 255), True),
            ("DIC", None, None, True),
            ("BF_10x", None, (12, 12, 12), True),
            ("phase contrast", None, None, True),
            ("BFP", None, None, False),
            ("tdTomato", None, None, False),
            ("Phalloidin", None, None, False),
            ("pHluorin", None, None, False),
            ("Transferrin", None, None, False),
            ("DIC", 520.0, (255, 255, 255), False),
            ("plain", None, (255, 255, 255), True),
        ],
    )
    def test_transmitted_light_needs_no_emission_and_a_whole_token_or_white(self, name, emission, color, expected):
        assert is_transmitted_light(name, emission, color) is expected

    def test_the_state_line_names_each_moved_channel_once(self) -> None:
        notes = colour_notes(["DAPI", "GFP", "mCherry", "Cy5"], [460, 509, 600, 700])
        assert notes == ["Cy5 is shown in yellow because magenta was taken"]
        assert colour_notes(["GFP", "Cy5"], [509, 700]) == []

    def test_magenta_bin_collisions_keep_the_longer_red_probe_in_magenta(self) -> None:
        """Within 546-640 nm, longer probes keep magenta and displaced probes move yellow, cyan, then gray."""
        assert channel_colormaps(["tdTomato", "mCherry"], [581, 610]) == ["yellow", "magenta"]
        assert channel_colormaps(["Cy3", "mCherry"], [570, 610]) == ["yellow", "magenta"]
        assert channel_colormaps(["Cy3", "mCherry", "Cy5"], [570, 610, 670]) == ["yellow", "magenta", "cyan"]
        # Three probes in the magenta bin: longest keeps magenta, next yellow, shortest cyan.
        assert channel_colormaps(["TRITC", "tdTomato", "mCherry"], [576, 581, 610]) == ["cyan", "yellow", "magenta"]
        # Four probes in the magenta bin: fourth falls back to gray.
        assert channel_colormaps(["p1", "p2", "p3", "p4"], [560, 570, 581, 610]) == [
            "gray",
            "cyan",
            "yellow",
            "magenta",
        ]
        # Other bins unchanged: DAPI+BFP stays cyan, blue (ascending in the blue bin).
        assert channel_colormaps(["DAPI", "BFP"], [461, 448]) == ["cyan", "blue"]
        assert colour_notes(["Cy3", "mCherry"], [570, 610]) == ["Cy3 is shown in yellow because magenta was taken"]

    def test_an_rgb_layer_gets_blending_and_no_colormap(self) -> None:
        assert display_defaults(["green"], 0, base=True, rgb=True) == {"blending": BASE_BLENDING}
        assert display_defaults(["green"], 0, base=False) == {"blending": STACK_BLENDING, "colormap": "green"}


# --- the composite and its base ----------------------------------------------


def _load(viewer, pairs, path="/data/a.nd2", blend=True):
    """A registered load whose layers carry records, the way the doors leave them.

    Added descending, as `load_order` adds them, so (0, 0) is at the top.
    EVERY layer starts additive, recorded as additive: no base is pre-set, so
    a test that asserts a base is asserting what `refresh` derived and not
    what this fixture wrote. (The doors themselves mark a provisional base;
    the refresh after them is what this file tests.)
    """
    load_id = new_load_id()
    built = {}
    for position, channel in load_order(pairs):
        record = LayerRecord(
            load_id=load_id,
            source_path=path,
            position_index=position,
            channel_index=channel,
            coordinate_mode="pixel",
            blending=STACK_BLENDING if blend else "",
            colormap="green",
        ).as_dict()
        layer = viewer.add_image(
            np.zeros((4, 6), np.uint16),
            name=f"{path[-5]}_p{position}_c{channel}",
            metadata={METADATA_KEY: record, "physical_scale": (1.0, 1.0)},
            blending=STACK_BLENDING if blend else "translucent_no_depth",
        )
        built[(position, channel)] = layer
    ordered = [built[pair] for pair in load_order(pairs)]
    registry.register(viewer, load_id, ordered, snapshot={"path": path, "channel_names": ["a", "b", "c"]})
    for (position, channel), layer in built.items():
        registry.note_recipe(
            viewer,
            layer,
            Recipe(position=position, channel=channel, strategy="eager", resample=("off",), coordinate_mode="pixel"),
        )
    entry = for_viewer(viewer).add(
        path,
        {"path": path},
        Selection(positions=tuple(sorted({p for p, _ in pairs})), channels=tuple(sorted({c for _, c in pairs}))),
        load_id,
    )
    entry.applied_pairs = frozenset(pairs)
    return entry, built


def _blendings(viewer) -> list[tuple[str, str]]:
    return [(layer.name, layer.blending) for layer in viewer.layers]


class TestTheBaseOfAComposite:
    def test_the_bottom_most_layer_is_the_base_and_the_rest_add(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (0, 2)))
        _display.refresh(viewer)
        assert _blendings(viewer) == [
            ("a_p0_c2", BASE_BLENDING),
            ("a_p0_c1", STACK_BLENDING),
            ("a_p0_c0", STACK_BLENDING),
        ]

    def test_each_position_has_its_own_base(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.refresh(viewer)
        assert _blendings(viewer) == [
            ("a_p1_c1", BASE_BLENDING),
            ("a_p1_c0", STACK_BLENDING),
            ("a_p0_c1", BASE_BLENDING),
            ("a_p0_c0", STACK_BLENDING),
        ]

    def test_a_reorder_moves_the_base(self) -> None:
        """The base follows the list: after C0 is dragged to the bottom, it is the base."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        viewer.layers.move(1, 0)
        assert _blendings(viewer) == [("a_p0_c0", BASE_BLENDING), ("a_p0_c1", STACK_BLENDING)]

    def test_hiding_the_base_hands_over_to_the_next_visible_layer(self) -> None:
        """Otherwise the composite would add onto whatever lies below it."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (0, 2)))
        _display.watch(viewer)
        _display.refresh(viewer)
        viewer.layers["a_p0_c2"].visible = False
        assert _blendings(viewer) == [
            ("a_p0_c2", STACK_BLENDING),
            ("a_p0_c1", BASE_BLENDING),
            ("a_p0_c0", STACK_BLENDING),
        ]
        viewer.layers["a_p0_c2"].visible = True
        assert _blendings(viewer)[0] == ("a_p0_c2", BASE_BLENDING)
        assert _blendings(viewer)[1] == ("a_p0_c1", STACK_BLENDING)

    def test_a_blending_changed_by_hand_is_never_touched(self) -> None:
        """Through a reorder and a refresh, in both directions."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        viewer.layers["a_p0_c0"].blending = "minimum"
        viewer.layers["a_p0_c1"].blending = "opaque"
        viewer.layers.move(1, 0)
        _display.refresh(viewer)
        assert _blendings(viewer) == [("a_p0_c0", "minimum"), ("a_p0_c1", "opaque")]

    def test_a_layer_without_a_record_is_left_alone(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)))
        viewer.layers["a_p0_c1"].metadata = {}
        viewer.layers["a_p0_c1"].blending = "additive"
        _display.refresh(viewer)
        assert viewer.layers["a_p0_c1"].blending == "additive"
        # and, being nobody's, it is not the base: the recorded layer is.
        assert viewer.layers["a_p0_c0"].blending == BASE_BLENDING

    def test_a_record_without_a_blending_is_left_alone(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)), blend=False)
        _display.refresh(viewer)
        assert {blending for _name, blending in _blendings(viewer)} == {"translucent_no_depth"}

    def test_the_record_follows_what_was_set(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        viewer.layers.move(1, 0)
        for layer in viewer.layers:
            assert layer.metadata[METADATA_KEY]["blending"] == layer.blending

    def test_two_files_at_one_origin_each_keep_a_base(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)), path="/data/a.nd2")
        _load(viewer, ((0, 0), (0, 1)), path="/data/b.nd2")
        _display.refresh(viewer)
        assert _blendings(viewer) == [
            ("a_p0_c1", BASE_BLENDING),
            ("a_p0_c0", STACK_BLENDING),
            ("b_p0_c1", BASE_BLENDING),
            ("b_p0_c0", STACK_BLENDING),
        ]


# --- the gallery ---------------------------------------------------------------


def _tiles(stride: int, nlayers: int, hidden: tuple[int, ...] = ()) -> dict[tuple[int, int], tuple[int, ...]]:
    """napari's own tile assignment, list index by tile, on whichever version is installed.

    0.7 and 0.8 take the layer count; 0.9 takes the layers themselves and
    reads only ``visible`` off them.
    """
    grid = GridCanvas(enabled=True, stride=stride)
    try:
        return dict(grid.iter_viewboxes(nlayers))
    except TypeError:
        stand_ins = [types.SimpleNamespace(visible=index not in hidden) for index in range(nlayers)]
        return dict(grid.iter_viewboxes(stand_ins))


class TestTheChunkingIsNaparis:
    """The invariant this module keeps is exactly what napari's grid needs.

    napari puts list indices ``k*s .. k*s+s-1`` in tile ``k`` (counted from the
    bottom of the list for a positive stride, from the top for a negative one).
    Whole composites of one size back to back, with nothing else in the list,
    is therefore one composite per tile, and only then.
    """

    def test_a_negative_stride_reads_the_list_from_the_top(self) -> None:
        # four layers, bottom first: (1,1) (1,0) (0,1) (0,0); position 0 is the top two
        tiles = _tiles(-2, 4)
        assert tiles[(0, 0)] == (2, 3), "position 0, the top of the list, is the first tile"
        assert tiles[(0, 1)] == (0, 1)

    def test_a_positive_stride_reads_it_from_the_bottom(self) -> None:
        tiles = _tiles(2, 4)
        assert tiles[(0, 0)] == (0, 1), "position 1 would be the first tile"

    def test_hiding_a_layer_never_moves_another_composite_into_its_tile(self) -> None:
        """0.9 drops tiles that hold no visible layer; the grouping itself is by list index."""
        tiles = _tiles(-2, 4, hidden=(3,))
        occupied = [indices for indices in tiles.values() if indices]
        assert (2,) in occupied or (2, 3) in occupied, "position 0's visible layer is still alone in its tile"
        assert all(not ({0, 1} & set(indices) and {2, 3} & set(indices)) for indices in occupied)

    def test_a_foreign_layer_at_the_bottom_mixes_a_tile_with_a_negative_stride(self) -> None:
        """Which is why any foreign layer turns the plugin's gallery off."""
        tiles = _tiles(-2, 5)
        assert tiles[(0, 0)] == (3, 4)
        assert tiles[(0, 1)] == (1, 2)
        assert tiles[(1, 0)] == (0,), "the foreign layer at index 0 shares no tile, but"
        # ... the composites above it are (1,2) and (3,4): index 2 is (0,1) and
        # index 1 is (1,0) with our list order, so tile (0,1) holds two positions.


def _g(viewer):
    """The grid model, through the accessor that knows where each napari version keeps it."""
    return _display._grid(viewer)


def _grid(viewer) -> tuple[bool, int]:
    return (_g(viewer).enabled, _g(viewer).stride)


class TestTheGallery:
    def test_two_positions_are_a_gallery_with_the_stride_of_the_composite(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        assert _display.gallery_owner(viewer) == "plugin"
        assert "2 positions are shown side by side" in _display.gallery_sentence(viewer)

    def test_a_grid_that_already_holds_the_stride_is_still_the_plugins(self) -> None:
        """napari's Preferences can seed a new viewer's stride; a console write can too.

        The reviewed commit recorded the stride only when it wrote it, so such a
        grid was handed to the user on the next refresh and a foreign layer then
        left it on with mixed tiles.
        """
        viewer = ViewerModel()
        _g(viewer).stride = -2
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        assert _display.gallery_owner(viewer) == "plugin"
        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")
        assert _g(viewer).enabled is False
        assert "'Labels' is not part of an ND2 position" in _display.gallery_sentence(viewer)

    def test_a_shape_too_small_for_the_composites_is_sized_to_fit(self) -> None:
        """napari wraps tile indices modulo rows x columns, folding the last positions onto the first."""
        viewer = ViewerModel()
        _g(viewer).shape = (1, 2)
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        assert tuple(_g(viewer).shape) == (-1, -1)

    def test_a_shape_the_user_sets_that_wraps_is_theirs_and_is_said(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).shape = (1, 2)
        assert _display.gallery_owner(viewer) == "user"
        assert tuple(_g(viewer).shape) == (1, 2), "left alone"
        assert "shape 1 x 2" in _display.gallery_sentence(viewer)
        assert "its tiles do not show one position each" in _display.gallery_sentence(viewer)
        _g(viewer).shape = (2, 2)
        assert _display.gallery_sentence(viewer) == "", "a user shape that fits is not described"

    def test_the_user_turning_the_gallery_off_is_told_how_it_comes_back(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).enabled = False
        assert "the grid was turned off by hand" in _display.gallery_sentence(viewer)

    def test_a_replaced_layer_is_heard(self) -> None:
        """``layers[i] = other`` fires ``changed``, not inserted or removed."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        from napari.layers import Labels

        viewer.layers[0] = Labels(np.zeros((4, 6), np.uint8), name="Labels")
        assert _g(viewer).enabled is False

    def test_a_split_single_position_file_is_said(self) -> None:
        """Dragging one layer of a file between another file's layers sums the two; no gallery is involved."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)), path="/data/a.nd2")
        _load(viewer, ((0, 0), (0, 1)), path="/data/b.nd2")
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _display.gallery_sentence(viewer) == ""
        viewer.layers.move(3, 1)  # b's top layer down between a's: both files are now split
        assert "are no longer together in the layer list" in _display.gallery_sentence(viewer)
        assert "add onto the layers between them" in _display.gallery_sentence(viewer)

    def test_one_position_is_not(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)))
        _display.refresh(viewer)
        assert _grid(viewer) == (False, 1)
        assert _display.gallery_sentence(viewer) == ""

    def test_a_foreign_layer_turns_it_off_and_says_so(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)

        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")

        assert _g(viewer).enabled is False
        assert "'Labels' is not part of an ND2 position" in _display.gallery_sentence(viewer)
        assert _display.gallery_owner(viewer) == "plugin", "still the plugin's to turn on again"

        viewer.layers.remove("Labels")
        assert _grid(viewer) == (True, -2), "whole again, so on again"
        assert "side by side" in _display.gallery_sentence(viewer)

    def test_a_reorder_that_splits_a_composite_turns_it_off(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        # drag (1,1) from the bottom to the top: position 1 is now split
        viewer.layers.move(0, 4)
        assert _g(viewer).enabled is False
        assert "position 1 of a.nd2 are no longer together" in _display.gallery_sentence(viewer)

    def test_composites_of_unequal_size_turn_it_off(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        viewer.layers.remove("a_p1_c0")
        assert _g(viewer).enabled is False
        assert "position 1 of a.nd2 has 1 channel where position 0 of a.nd2 has 2" in _display.gallery_sentence(viewer)

    def test_a_second_file_of_the_same_shape_keeps_it_on(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)), path="/data/a.nd2")
        _display.watch(viewer)
        _display.refresh(viewer)
        _display.before_batch(viewer)
        assert _g(viewer).enabled is False, "off while the list changes"
        _load(viewer, ((0, 0), (0, 1)), path="/data/b.nd2")
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        assert "3 positions are shown side by side, one per tile, from 2 files" in _display.gallery_sentence(viewer)

    def test_a_second_file_with_another_channel_count_turns_it_off(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)), path="/data/a.nd2")
        _display.refresh(viewer)
        _display.before_batch(viewer)
        _load(viewer, ((0, 0), (0, 1), (0, 2)), path="/data/b.nd2")
        _display.refresh(viewer)
        assert _g(viewer).enabled is False
        # The odd one out is named: most composites have 2 channels.
        assert "position 0 of b.nd2 has 3 channels where position 0 of a.nd2 has 2" in _display.gallery_sentence(viewer)

    def test_a_grid_the_user_turned_on_is_left_alone(self) -> None:
        viewer = ViewerModel()
        _g(viewer).enabled = True
        _g(viewer).stride = 7
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.refresh(viewer)
        assert _grid(viewer) == (True, 7)
        assert _display.gallery_owner(viewer) == "user"
        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")
        _display.refresh(viewer)
        assert _grid(viewer) == (True, 7), "and never turned off by this plugin"

    def test_the_user_turning_the_gallery_off_keeps_it_off_until_the_next_press(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).enabled = False
        assert _display.gallery_owner(viewer) == "user"
        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")
        viewer.layers.remove("Labels")
        assert _g(viewer).enabled is False, "a layer event does not bring it back"

        _display.on_press(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2), "a press is a fresh request for the default"

    def test_the_user_turning_the_gallery_back_on_gets_it_under_the_rule_again(self) -> None:
        """Off and on again with the grid button, stride untouched: the plugin's gallery, not a user grid.

        Then an Update that changes the composites re-tiles it (the reviewed
        commit left the old stride under three-layer composites: mixed tiles).
        """
        viewer = ViewerModel()
        entry, _built = _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).enabled = False
        assert _display.gallery_owner(viewer) == "user"
        _g(viewer).enabled = True
        assert _display.gallery_owner(viewer) == "plugin"
        assert "2 positions are shown side by side" in _display.gallery_sentence(viewer)

        with _display.mutating(viewer):
            assert _g(viewer).enabled is False, "off while the list changes"
            for position in (1, 0):
                layer = viewer.add_image(
                    np.zeros((4, 6), np.uint16),
                    name=f"a_p{position}_c2",
                    metadata={
                        METADATA_KEY: LayerRecord(
                            entry.load_id, "/data/a.nd2", position, 2, "pixel", blending=STACK_BLENDING
                        ).as_dict()
                    },
                    blending=STACK_BLENDING,
                )
                registry.adopt(viewer, entry.load_id, [layer])
                viewer.layers.move(len(viewer.layers) - 1, _files.insertion_index(viewer, entry, (position, 2)))
        assert _grid(viewer) == (True, -3)

    def test_the_grid_button_with_a_foreign_layer_present_is_the_users_grid_and_is_said(self) -> None:
        """Once no gallery is possible the found stride is restored, so the button gives napari's grid."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).enabled = False
        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")
        assert _grid(viewer) == (False, 1), "found stride restored while grid was off"
        assert "turned off by hand" not in _display.gallery_sentence(viewer)
        _g(viewer).enabled = True
        assert _g(viewer).enabled is True, "never turned off under their finger"
        assert _display.gallery_owner(viewer) == "user"
        assert "The grid is yours (stride 1) and its tiles do not show one position each" in (
            _display.gallery_sentence(viewer)
        )

    def test_the_grid_button_is_never_dead_after_a_gallery(self) -> None:
        """One position left after a gallery restores the found stride and gives napari's normal grid."""
        viewer = ViewerModel()
        _entry, built = _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        for pair in ((1, 0), (1, 1)):
            viewer.layers.remove(built[pair])
        assert _grid(viewer) == (False, 1), "one position is no gallery and found stride 1 is restored"
        _g(viewer).enabled = True
        assert _grid(viewer) == (True, 1)
        assert _display.gallery_owner(viewer) == "user"
        assert _display.gallery_sentence(viewer) == "", "one position in napari's normal stride-1 grid: nothing to say"
        _g(viewer).enabled = False
        assert _display.gallery_sentence(viewer) == "", "no gallery to bring back, nothing to say"

    def test_restores_found_stride_and_shape_only_when_still_the_plugins(self) -> None:
        """Found grid values come back only when the grid still holds the plugin's own values."""
        viewer = ViewerModel()
        _g(viewer).stride = 2
        _g(viewer).shape = (1, 2)
        _entry, built = _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        assert tuple(_g(viewer).shape) == (-1, -1)

        # Gallery becomes impossible -> found (stride=2, shape=(1, 2)) restored while off.
        for pos in (1, 2, 3):
            for ch in (0, 1):
                viewer.layers.remove(built[(pos, ch)])
        assert _grid(viewer) == (False, 2)
        assert tuple(_g(viewer).shape) == (1, 2)

        # If the user edited the stride while the gallery was off, restoring must not overwrite it.
        viewer2 = ViewerModel()
        _entry2, built2 = _load(viewer2, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer2)
        _display.refresh(viewer2)
        _g(viewer2).enabled = False
        _g(viewer2).stride = 3
        for pair in ((1, 0), (1, 1)):
            viewer2.layers.remove(built2[pair])
        assert _grid(viewer2) == (False, 3), "user's stride is left alone"

    def test_user_changed_base_is_kept_and_named_only_when_additive_over_layer_below(self) -> None:
        """A base re-blended to additive keeps it; the notice fires only for additive over a layer below."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1)), path="/data/a.nd2")
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _blendings(viewer) == [("a_p0_c1", BASE_BLENDING), ("a_p0_c0", STACK_BLENDING)]
        assert _display.base_sentence(viewer) == ""

        # Nothing lies below this composite, so additive base produces no warning.
        viewer.layers["a_p0_c1"].blending = "additive"
        _display.refresh(viewer)
        assert _blendings(viewer) == [("a_p0_c1", "additive"), ("a_p0_c0", STACK_BLENDING)]
        assert _display.base_sentence(viewer) == ""

        # Place another layer below it: now additive base adds onto what lies below.
        viewer.add_image(np.zeros((4, 6), np.uint16), name="below")
        viewer.layers.move(len(viewer.layers) - 1, 0)
        _display.refresh(viewer)
        assert _display.base_sentence(viewer) == (
            "Position 0 of a.nd2 has no opaque base, so it adds onto the layers below."
        )

        # Non-additive modes (minimum, multiplicative, opaque) clear the notice.
        for mode in ("minimum", "multiplicative", "opaque"):
            viewer.layers["a_p0_c1"].blending = mode
            _display.refresh(viewer)
            assert _display.base_sentence(viewer) == "", f"unexpected notice for blending={mode}"

    def test_clamps_only_empty_non_displayed_axes_and_reports_them(self) -> None:
        """Only axes whose current slider lies outside the new layers' world extent move."""
        viewer = ViewerModel()
        tall = viewer.add_image(np.zeros((11, 8, 8), np.uint16), name="tall", axis_labels=("Z", "Y", "X"))
        assert tall is not None
        # napari parks Z in the middle (5); add a shorter stack of Z=3 and T=7.
        viewer.dims.set_point(0, 5.0)
        short = viewer.add_image(
            np.zeros((7, 3, 8, 8), np.uint16),
            name="short",
            axis_labels=("T", "Z", "Y", "X"),
            metadata={
                METADATA_KEY: LayerRecord("lid", "/data/short.nd2", 0, 0, "pixel").as_dict(),
            },
        )
        # Put T at 2 (already inside 0..6) and Z at 5 (outside 0..2).
        viewer.dims.set_point(0, 2.0)
        viewer.dims.set_point(1, 5.0)

        moved = _display.clamp_sliders_for_new_layers(viewer, [short])

        assert moved == [("Z", 1)]
        assert viewer.dims.current_step[0] == 2, "in-range T slider untouched"
        assert viewer.dims.current_step[1] == 1, "out-of-range Z slider moved to middle of short stack"
        assert _display.slider_sentence(viewer) == "Moved the Z slider to 1 so short.nd2 is in view."

        # Calling again when already in range moves nothing and clears the sentence.
        assert _display.clamp_sliders_for_new_layers(viewer, [short]) == []
        assert _display.slider_sentence(viewer) == ""

    def test_slider_clamping_works_in_physical_world_coordinates_and_inside_a_gallery(self) -> None:
        viewer = ViewerModel()
        # File A: 2 positions in um, Z=11 * 2.0 um -> world Z [0, 20], gallery on.
        load_a = new_load_id()
        layers_a = []
        for pos, ch in load_order(((0, 0), (0, 1), (1, 0), (1, 1))):
            rec = LayerRecord(load_a, "/data/a.nd2", pos, ch, "physical", blending=STACK_BLENDING).as_dict()
            layers_a.append(
                viewer.add_image(
                    np.zeros((11, 8, 8), np.uint16),
                    name=f"a_p{pos}_c{ch}",
                    scale=(2.0, 0.5, 0.5),
                    axis_labels=("Z", "Y", "X"),
                    blending=STACK_BLENDING,
                    metadata={METADATA_KEY: rec},
                )
            )
        registry.register(viewer, load_a, layers_a, snapshot={"path": "/data/a.nd2"})
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2)
        viewer.dims.set_point(0, 16.0)

        # File B: 1 position in um, Z=3 * 2.0 um -> world Z [0, 4] (16.0 is outside).
        load_b = new_load_id()
        layers_b = []
        for ch in (1, 0):
            rec = LayerRecord(load_b, "/data/b.nd2", 0, ch, "physical", blending=STACK_BLENDING).as_dict()
            layers_b.append(
                viewer.add_image(
                    np.zeros((3, 8, 8), np.uint16),
                    name=f"b_p0_c{ch}",
                    scale=(2.0, 0.5, 0.5),
                    axis_labels=("Z", "Y", "X"),
                    blending=STACK_BLENDING,
                    metadata={METADATA_KEY: rec},
                )
            )
        registry.register(viewer, load_b, layers_b, snapshot={"path": "/data/b.nd2"})
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -2), "gallery stays on with matching 2-channel file"

        moved = _display.clamp_sliders_for_new_layers(viewer, layers_b)
        assert moved == [("Z", 1)]
        assert viewer.dims.point[0] == pytest.approx(2.0)
        assert "Moved the Z slider to 1 so b.nd2 is in view." in _display.slider_sentence(viewer)
        # No handler connected to viewer.dims.events by _display.
        assert all(key[0] != "dims" for key in _display._states[viewer].handlers)

    def test_turning_off_a_grid_of_their_own_is_not_called_the_gallery(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).stride = 1  # theirs now
        _g(viewer).enabled = False
        assert "turned off by hand" not in _display.gallery_sentence(viewer)

    def test_a_stride_written_while_the_gallery_was_off_is_not_called_turned_off_by_hand(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")
        assert _g(viewer).enabled is False
        _g(viewer).stride = 3
        assert "turned off by hand" not in _display.gallery_sentence(viewer)

    def test_a_grid_on_before_a_single_position_load_is_the_users_and_is_paused_for_a_batch(self) -> None:
        viewer = ViewerModel()
        _g(viewer).enabled = True
        _load(viewer, ((0, 0), (0, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _display.gallery_owner(viewer) == "user"
        with _display.mutating(viewer):
            assert _g(viewer).enabled is False
        assert _g(viewer).enabled is True

    def test_a_user_stride_that_mixes_tiles_is_said_and_never_written(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _grid(viewer) == (True, -3)
        _g(viewer).stride = 2
        _display.refresh(viewer)
        assert _grid(viewer) == (True, 2), "left alone"
        assert "The grid is yours (stride 2) and its tiles do not show one position each" in (
            _display.gallery_sentence(viewer)
        )
        _g(viewer).stride = 3
        _display.refresh(viewer)
        assert _grid(viewer) == (True, 3)
        assert _display.gallery_sentence(viewer) == "", "a user stride that tiles whole composites is not described"

    def test_the_user_changing_the_stride_takes_the_grid_over(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        _g(viewer).stride = 1
        assert _display.gallery_owner(viewer) == "user"
        viewer.add_labels(np.zeros((4, 6), np.uint8), name="Labels")
        assert _grid(viewer) == (True, 1)

    def test_the_stride_follows_the_composite_when_update_adds_a_channel(self) -> None:
        viewer = ViewerModel()
        entry, _built = _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.refresh(viewer)
        with _display.mutating(viewer):
            assert _g(viewer).enabled is False
            for position in (1, 0):
                layer = viewer.add_image(
                    np.zeros((4, 6), np.uint16),
                    name=f"a_p{position}_c2",
                    metadata={
                        METADATA_KEY: LayerRecord(
                            entry.load_id, "/data/a.nd2", position, 2, "pixel", blending=STACK_BLENDING
                        ).as_dict()
                    },
                    blending=STACK_BLENDING,
                )
                registry.adopt(viewer, entry.load_id, [layer])
                index = _files.insertion_index(viewer, entry, (position, 2))
                viewer.layers.move(len(viewer.layers) - 1, index)
        assert _grid(viewer) == (True, -3)
        assert _blendings(viewer)[0] == ("a_p1_c2", BASE_BLENDING)
        assert _blendings(viewer)[3] == ("a_p0_c2", BASE_BLENDING)
        assert _blendings(viewer)[1] == ("a_p1_c1", STACK_BLENDING), "the old base handed over"

    def test_a_users_grid_is_paused_for_a_batch_and_put_back_exactly(self) -> None:
        """Their grid is not fed half a batch; afterwards it is theirs again, stride and shape as they were."""
        viewer = ViewerModel()
        _g(viewer).enabled = True
        _g(viewer).stride = 1
        _g(viewer).shape = (2, -1)
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _display.gallery_owner(viewer) == "user"
        with _display.mutating(viewer):
            assert _g(viewer).enabled is False
            assert "Grid off while a file is loading" in _display.gallery_sentence(viewer)
            _load(viewer, ((0, 0), (0, 1)), path="/data/b.nd2")
        assert (_g(viewer).enabled, _g(viewer).stride, tuple(_g(viewer).shape)) == (True, 1, (2, -1))
        assert _display.gallery_owner(viewer) == "user"

    def test_nothing_is_written_while_a_readers_batch_is_landing(self) -> None:
        """The seal refreshes; the inserts before it must not be read as foreign layers."""
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        from napari_nd2_loader._registry import tickets

        data = np.zeros((4, 6), np.uint16)
        tickets.open(viewer, "pending", "/data/c.nd2", {}, [data])
        _display.before_batch(viewer)
        assert _display.gallery_sentence(viewer) == "Gallery off while a file is loading."
        viewer.add_image(data, name="landing")
        assert _display.gallery_sentence(viewer) == "Gallery off while a file is loading.", "not re-decided mid-batch"
        tickets.abandon(viewer)
        viewer.layers.remove("landing")
        assert _grid(viewer) == (True, -2)

    def test_visibility_hooks_die_with_their_layers(self) -> None:
        import gc

        viewer = ViewerModel()
        entry, built = _load(viewer, ((0, 0), (0, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        state = _display._states[viewer]
        assert len(state.layer_hooks) == 2
        viewer.layers.remove(built[(0, 1)])
        del built, entry
        gc.collect()
        assert len(state.layer_hooks) == 1

    def test_watch_connects_once_per_viewer(self) -> None:
        viewer = ViewerModel()
        before = len(viewer.layers.events.inserted.callbacks)
        _display.watch(viewer)
        _display.watch(viewer)
        assert len(viewer.layers.events.inserted.callbacks) == before + 1

    def test_listeners_hear_every_refresh_and_are_held_weakly(self) -> None:
        viewer = ViewerModel()
        heard = []

        class Panel:
            def told(self):
                heard.append(True)

        panel = Panel()
        _display.add_listener(viewer, panel.told)
        _display.add_listener(viewer, panel.told)
        _display.refresh(viewer)
        assert heard == [True]
        del panel
        import gc

        gc.collect()
        _display.refresh(viewer)
        assert heard == [True], "a dead listener is dropped, not called"


# --- a wiped record -----------------------------------------------------------


class TestAWipedRecordIsNotDuplicated:
    def test_the_pair_is_not_added_again_and_the_layer_is_named(self) -> None:
        viewer = ViewerModel()
        entry, built = _load(viewer, ((0, 0), (0, 1)))
        built[(0, 1)].metadata = {}

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.add == ()
        assert plan.undescribed == ((0, 1),)
        assert plan.restored == ()
        assert not plan
        assert "1 layer of this file has lost its description" in plan.summary()
        assert "Delete it from the layer list" in plan.summary()

    def test_the_rest_of_the_press_still_goes_through(self) -> None:
        viewer = ViewerModel()
        entry, built = _load(viewer, ((0, 0), (0, 1)))
        built[(0, 1)].metadata = {}
        entry.selection = Selection(positions=(0,), channels=(0, 1, 2))

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.add == ((0, 2),)
        assert plan.undescribed == ((0, 1),)
        assert "1 to add" in plan.summary()
        assert "1 left as it is, its description was cleared" in plan.summary()

    def test_a_group_wide_change_is_held_back_by_it(self) -> None:
        viewer = ViewerModel()
        entry, built = _load(viewer, ((0, 0), (0, 1)))
        built[(0, 1)].metadata = {}
        entry.selection = Selection(positions=(0,), channels=(0, 1), units="physical")

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.transform == ()
        assert plan.held_back == ((0, 0),)
        assert "lost its description" in plan.summary()

    def test_a_layer_with_neither_record_nor_recipe_stops_the_group(self) -> None:
        viewer = ViewerModel()
        entry, built = _load(viewer, ((0, 0), (0, 1)))
        built[(0, 1)].metadata = {}
        registry.note_recipe(viewer, built[(0, 1)], None)

        plan = plan_update(entry, viewer, lazy_wanted=False)

        assert plan.blocked.startswith("1 of these layers has lost its description")


# --- loop guard, no I/O, and dims isolation -----------------------------------


class TestLoopGuardAndIsolation:
    def test_synchronous_reentry_more_than_once_trips_guard_and_disables_viewer(self, caplog) -> None:
        import logging

        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        assert not _display.loop_guard_tripped(viewer)

        calls = []

        def hostile_listener():
            calls.append(len(calls) + 1)
            # Re-enter refresh unconditionally from inside refresh's listener.
            _display.refresh(viewer)

        _display.add_listener(viewer, hostile_listener)
        with caplog.at_level(logging.WARNING, logger="napari_nd2_loader"):
            _display.refresh(viewer)

        assert _display.loop_guard_tripped(viewer) is True
        # Depth 1 (initial) -> listener #1 -> depth 2 (1st re-entry, allowed) -> listener #2 -> depth 3 (trips!)
        assert len(calls) == 2
        warnings = [r.message for r in caplog.records if "disabled display management" in r.message]
        assert len(warnings) == 1
        state = _display._states[viewer]
        assert state.disabled is True
        assert state.handlers == {}
        assert len(state.layer_hooks) == 0
        # The viewer itself keeps working normally after the guard trips.
        viewer.add_image(np.zeros((4, 4), np.uint16), name="keeps_working")
        _display._grid(viewer).enabled = False
        assert len(viewer.layers) == 5

    def test_one_reentry_does_not_trip_the_guard(self) -> None:
        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)

        fired = []

        def once():
            if not fired:
                fired.append(True)
                _display.refresh(viewer)

        _display.add_listener(viewer, once)
        _display.refresh(viewer)
        assert fired == [True]
        assert not _display.loop_guard_tripped(viewer)

    def test_display_machinery_performs_no_data_io_on_lazy_layers(self) -> None:
        import dask.array as da

        computed = []
        armed = [False]

        def tracked_block(block_id=None):
            if armed[0]:
                computed.append(block_id)
                raise AssertionError("display machinery must never trigger pixel reads")
            return np.zeros((1, 4, 4), dtype=np.uint16)

        viewer = ViewerModel()
        load_id = new_load_id()
        built = []
        for pos, ch in ((1, 1), (1, 0), (0, 1), (0, 0)):
            arr = da.map_blocks(tracked_block, chunks=((1, 1), (4,), (4,)), dtype=np.uint16)
            record = LayerRecord(
                load_id=load_id,
                source_path="/data/lazy.nd2",
                position_index=pos,
                channel_index=ch,
                coordinate_mode="pixel",
                blending=BASE_BLENDING if ch == 1 else STACK_BLENDING,
                colormap="magenta" if ch == 0 else "cyan",
            ).as_dict()
            lay = viewer.add_image(
                arr,
                name=f"lazy_p{pos}_c{ch}",
                contrast_limits=(0, 100),
                blending=record["blending"],
                metadata={METADATA_KEY: record},
            )
            built.append(lay)
        armed[0] = True
        computed.clear()
        registry.register(viewer, load_id, built, snapshot={"channel_names": ["c0", "c1"]})

        _display.watch(viewer)
        _display.refresh(viewer)
        _display.before_batch(viewer)
        _display.refresh(viewer)
        built[0].visible = False
        built[0].visible = True
        viewer.layers.move(0, 3)
        viewer.layers.move(3, 0)
        grid = _display._grid(viewer)
        grid.enabled = False
        grid.enabled = True

        assert computed == []
        assert not _display.loop_guard_tripped(viewer)

    def test_deferred_grid_echo_mismatch_loop_trips_guard(self, caplog) -> None:
        import logging

        viewer = ViewerModel()
        _load(viewer, ((0, 0), (0, 1), (1, 0), (1, 1)))
        _display.watch(viewer)
        _display.refresh(viewer)
        grid = _display._grid(viewer)
        state = _display._states[viewer]

        # Normal rapid grid toggles never trip the guard.
        for _ in range(30):
            grid.enabled = False
            grid.enabled = True
        assert not _display.loop_guard_tripped(viewer)

        # Simulate a broken external callback that mutates the grid away from
        # what _write_grid just wrote, producing consecutive unexpected echoes.
        with caplog.at_level(logging.WARNING, logger="napari_nd2_loader"):
            for shape in ((1, 1), (2, 2), (1, 2)):
                if state.disabled:
                    break
                state.expecting_echo = True
                state.intended = (True, -2, (-1, -1))
                grid.shape = shape

        assert _display.loop_guard_tripped(viewer) is True
        warnings = [r.message for r in caplog.records if "disabled display management" in r.message]
        assert len(warnings) == 1

    def test_dims_slider_steps_never_enter_display_machinery(self, monkeypatch) -> None:
        viewer = ViewerModel()
        load_id = new_load_id()
        built = []
        for ch in (1, 0):
            record = LayerRecord(
                load_id=load_id,
                source_path="/data/stack.nd2",
                position_index=0,
                channel_index=ch,
                coordinate_mode="pixel",
                blending=BASE_BLENDING if ch == 1 else STACK_BLENDING,
                colormap="gray",
            ).as_dict()
            built.append(
                viewer.add_image(
                    np.zeros((5, 8, 8), np.uint16),
                    name=f"stack_c{ch}",
                    blending=record["blending"],
                    metadata={METADATA_KEY: record},
                )
            )
        registry.register(viewer, load_id, built, snapshot={"channel_names": ["c0", "c1"]})
        _display.watch(viewer)
        _display.refresh(viewer)

        calls = []
        real_refresh = _display.refresh

        def spy_refresh(v):
            calls.append(v)
            return real_refresh(v)

        monkeypatch.setattr(_display, "refresh", spy_refresh)
        for z in range(5):
            viewer.dims.current_step = (z, 0, 0)
        viewer.dims.set_point(0, 2)

        assert calls == []
        assert not _display.loop_guard_tripped(viewer)

    def test_blending_event_immediately_updates_base_sentence(self) -> None:
        """Changing a base layer's blending to additive over a layer below updates the notice live."""
        viewer = ViewerModel()
        viewer.add_image(np.zeros((4, 8, 8), np.uint16), name="background")
        load_id = new_load_id()
        built = []
        for ch in (1, 0):
            record = LayerRecord(
                load_id=load_id,
                source_path="/data/stack.nd2",
                position_index=0,
                channel_index=ch,
                coordinate_mode="pixel",
                blending=BASE_BLENDING if ch == 1 else STACK_BLENDING,
                colormap="gray",
            ).as_dict()
            built.append(
                viewer.add_image(
                    np.zeros((4, 8, 8), np.uint16),
                    name=f"stack_c{ch}",
                    blending=record["blending"],
                    metadata={METADATA_KEY: record},
                )
            )
        registry.register(viewer, load_id, built, snapshot={"channel_names": ["c0", "c1"]})
        _display.watch(viewer)
        _display.refresh(viewer)
        assert _display.base_sentence(viewer) == ""

        # User flips the bottom layer's blending to additive -> base_sentence appears live.
        built[0].blending = "additive"
        assert "no opaque base" in _display.base_sentence(viewer)
        assert not _display.loop_guard_tripped(viewer)

        # User puts it back -> notice clears immediately.
        built[0].blending = BASE_BLENDING
        assert _display.base_sentence(viewer) == ""
        assert not _display.loop_guard_tripped(viewer)
