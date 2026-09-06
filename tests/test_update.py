"""Update, which is a difference and not a reload.

The whole point of the difference is what it does NOT do. A reload would be
simpler and would silently throw away every display property a user has set,
their layer names and their arrangement of the list. So the tests that matter
here are the ones that check nothing moved.

Driven against a real ``ViewerModel`` and real napari Image layers, because the
properties in question are napari's and a stand-in that merely stores them would
prove nothing about whether they survive a data swap.
"""

from __future__ import annotations

import math
import contextlib

import numpy as np
import pytest
from napari.layers import Image
from napari.components import ViewerModel

import napari_nd2._widget as widget_module
from napari_nd2 import _files, _settings
from napari_nd2._files import user_rows, for_viewer
from napari_nd2._widget import ND2ReaderWidget
from napari_nd2._registry import METADATA_KEY, registry

from ._fakes import make_nd2_class, patch_nd2_file

#: What a stubbed QMessageBox answers when a test wants the press to go ahead.
_OK = widget_module.QMessageBox.StandardButton.Ok


@pytest.fixture(autouse=True)
def _clean():
    _settings.reset_for_testing()
    _files.reset_for_testing()
    yield
    _settings.reset_for_testing()
    _files.reset_for_testing()


def _panel(
    qtbot,
    monkeypatch,
    *,
    axes=("C", "Z", "Y", "X"),
    shape=(4, 3, 8, 8),
    channels=("GFP", "RFP", "DAPI", "Cy5"),
    axes_calibrated=(True, True, True),
):
    data = np.arange(math.prod(shape), dtype=np.uint16).reshape(shape)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(
            data,
            axes,
            voxel=(2.0, 0.5, 0.5),
            channel_names=channels,
            axes_calibrated=axes_calibrated,
        ),
    )
    viewer = ViewerModel()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    # Shown, because napari shows a dock it adds and the memory confirmations ask
    # only where somebody can see the question. A hidden widget is refused instead.
    widget.show()
    widget._notify = lambda _message: None
    widget.set_path("sample.nd2")
    return widget, viewer


def _tick(widget, channels) -> None:
    for index, box in enumerate(widget._channel_checkboxes):
        box.setChecked(index in channels)


def _channel_of(layer) -> int:
    return int(layer.metadata[METADATA_KEY]["channel_index"])


def _by_channel(viewer) -> dict[int, Image]:
    return {_channel_of(layer): layer for layer in viewer.layers if METADATA_KEY in (layer.metadata or {})}


def _look(layer) -> dict:
    """Every display property a user can set and would hate to lose."""
    return {
        "contrast_limits": list(layer.contrast_limits),
        "colormap": layer.colormap.name,
        "gamma": layer.gamma,
        "opacity": layer.opacity,
        "blending": str(layer.blending),
        "visible": layer.visible,
        "name": layer.name,
    }


class TestEveryDisplayPropertySurvivesAnUpdate:
    def _dressed(self, qtbot, monkeypatch):
        """Three eager layers, each given a look of its own and a chosen order."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()
        assert len(viewer.layers) == 3, [layer.name for layer in viewer.layers]

        for channel, layer in _by_channel(viewer).items():
            layer.contrast_limits = [10.0 + channel, 900.0 - channel]
            layer.colormap = ("red", "green", "blue")[channel]
            layer.gamma = 0.5 + 0.1 * channel
            layer.opacity = 0.3 + 0.2 * channel
            layer.blending = "additive"
            layer.visible = channel != 1
            layer.name = f"a name the user chose {channel}"
        # An arrangement that is not the one a load produces.
        viewer.layers.move(0, 2)
        return widget, viewer

    def test_it_survives_an_update_that_swaps_adds_and_removes_at_once(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._dressed(qtbot, monkeypatch)
        kept = _by_channel(viewer)
        before = {channel: _look(layer) for channel, layer in kept.items() if channel in {0, 1}}
        objects = {channel: kept[channel] for channel in (0, 1)}
        # Channel 2 is about to go, so what has to survive is the order of the
        # two that stay.
        rows_before = [layer.name for layer in user_rows(viewer)]
        kept_order_before = [name for name in rows_before if name.endswith(("0", "1"))]

        # Eager to lazy, so 0 and 1 keep their object and get new data, 2 goes
        # and 3 arrives. Every phase of an update in one press.
        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {0, 1, 3})
        widget._update_into_napari()

        after = _by_channel(viewer)
        assert set(after) == {0, 1, 3}
        for channel in (0, 1):
            assert after[channel] is objects[channel], "the layer was rebuilt rather than updated"
            assert _look(after[channel]) == before[channel], f"channel {channel} lost a display property"
        rows_after = [layer.name for layer in user_rows(viewer)]
        assert [name for name in rows_after if name in kept_order_before] == kept_order_before, (
            "the arrangement the user chose was re-sorted"
        )

    def test_a_kept_layer_is_not_even_given_new_data(self, qtbot, monkeypatch) -> None:
        """No strategy change means no swap, so the array itself is untouched."""
        widget, viewer = self._dressed(qtbot, monkeypatch)
        kept = _by_channel(viewer)
        arrays = {channel: kept[channel].data for channel in (0, 1)}

        _tick(widget, {0, 1, 3})  # add one, remove one, strategy unchanged
        widget._update_into_napari()

        after = _by_channel(viewer)
        for channel in (0, 1):
            assert after[channel].data is arrays[channel], "a kept layer was handed a new array"


class TestWhatUpdateWillNotTouch:
    def test_a_foreign_layer_is_left_where_it_is(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        foreign = viewer.add_image(np.zeros((4, 6), np.uint16), name="someone elses")
        foreign.opacity = 0.11

        _tick(widget, {0, 2})
        widget._update_into_napari()

        assert foreign in list(viewer.layers)
        assert foreign.opacity == pytest.approx(0.11)
        assert foreign.name == "someone elses"

    def test_a_duplicate_of_one_of_ours_is_not_ours(self, qtbot, monkeypatch) -> None:
        """Its metadata is a perfect forgery, so only identity can answer."""
        from copy import deepcopy

        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        original = _by_channel(viewer)[1]
        copy = viewer.add_image(np.zeros((3, 8, 8), np.uint16), name="duplicate", metadata=deepcopy(original.metadata))

        _tick(widget, {0})  # channel 1 is deselected, so the original goes
        widget._update_into_napari()

        assert copy in list(viewer.layers), "a duplicate was removed with the group"
        assert original not in list(viewer.layers), "the real one should have gone"

    def test_a_manually_renamed_layer_is_still_found(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        renamed = _by_channel(viewer)[1]
        renamed.name = "nothing like the original"

        _tick(widget, {0})
        widget._update_into_napari()

        assert renamed not in list(viewer.layers), "renaming hid a layer from its own group"

    def test_a_second_open_of_the_same_file_is_one_entry(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()

        widget.set_path("sample.nd2")
        _tick(widget, {0, 1})

        assert len(for_viewer(viewer)) == 1
        assert not widget._current_plan(), "the same file, the same selection, nothing to do"


class TestTheButtonSaysWhatItWouldDo:
    def test_it_is_disabled_with_a_reason_when_there_is_no_difference(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()

        assert not widget._update_button.isEnabled()
        assert "already matches" in widget._update_preview_label.text()

    def test_it_is_disabled_with_a_reason_when_no_position_is_selected(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch, axes=("P", "C", "Z", "Y", "X"), shape=(2, 4, 3, 8, 8))
        for box in widget._position_checkboxes:
            box.setChecked(False)

        assert not widget._update_button.isEnabled()
        assert "position" in widget._update_preview_label.text()

        # The other half of the same guard: a position back, and no channel.
        widget._position_checkboxes[0].setChecked(True)
        _tick(widget, set())

        assert not widget._update_button.isEnabled()
        assert "channel" in widget._update_preview_label.text()

    def test_the_preview_counts_what_will_happen(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()

        _tick(widget, {0, 2, 3})

        text = widget._update_preview_label.text()
        assert "2 to add" in text, text
        assert "1 to remove" in text, text
        assert widget._update_button.isEnabled()


class TestTheUserOwnsWhatTheyPutInALayer:
    def _with_one_taken_over(self, qtbot, monkeypatch):
        """Two eager layers, one of which the user has replaced from the console."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        notes: list[str] = []
        widget._notify = notes.append
        mine = _by_channel(viewer)[0]
        mine.data = np.full((3, 8, 8), 7, np.uint16)
        return widget, viewer, notes, mine, mine.data

    def test_a_replaced_array_is_left_alone_and_named_while_the_rest_is_added_to(self, qtbot, monkeypatch) -> None:
        """layer.data = processed in the console makes that array theirs.

        The conflict is one outcome of the plan among six rather than a veto over
        the whole press, so an ADD goes through and the layer that is not ours is
        left exactly as it is, and named. An add is independent of the layer
        somebody took over, which a reload or a rescale is not. With no untick
        refused, the press says only what happened.
        """
        widget, viewer, notes, mine, theirs = self._with_one_taken_over(qtbot, monkeypatch)

        _tick(widget, {0, 1, 2})
        widget._update_into_napari()

        assert mine.data is theirs, "their array was overwritten"
        assert notes and "'sample_GFP' holds data this plugin did not put there" in notes[0], notes
        assert "left exactly as it is" in notes[0], notes
        assert set(_by_channel(viewer)) == {0, 1, 2}, "the add was independent and went through"
        assert len({tuple(float(value) for value in layer.scale) for layer in viewer.layers}) == 1
        said = " ".join(notes)
        assert "Unticking" not in said, "that sentence belongs to an untick, and this press has none"
        assert "Everything else this update asked for was done" in said, said

    def test_a_group_wide_change_is_held_back_while_one_layer_is_not_ours(self, qtbot, monkeypatch) -> None:
        """Seven rebuilt and one on the old footing is a broken picture.

        A strategy, resample or units change is a change to the whole file, so it
        is held back whole rather than applied to every layer it can reach.
        """
        widget, viewer, notes, mine, theirs = self._with_one_taken_over(qtbot, monkeypatch)
        untouched = _by_channel(viewer)[1]

        widget._memory_lazy_radio.setChecked(True)  # would swap channel 0 and 1
        widget._update_into_napari()

        assert mine.data is theirs, "their array was overwritten"
        assert not _files.is_lazy(untouched), "the group was rebuilt around the layer that could not be"
        assert notes and "'sample_GFP' holds data this plugin did not put there" in notes[0], notes
        assert "left alone too" in notes[0], notes

    def test_an_add_in_the_same_press_is_held_back_with_it(self, qtbot, monkeypatch) -> None:
        """A new layer is built on the footing the panel is asking for.

        Letting one in while the rest stay where they are makes the same split by
        the other door: three layers in pixels beside one in microns. The layer
        named as left alone is really left alone, scale and coordinate record.
        """
        widget, viewer, notes, mine, _theirs = self._with_one_taken_over(qtbot, monkeypatch)
        before = (tuple(float(value) for value in mine.scale), mine.metadata[METADATA_KEY]["coordinate_mode"])

        _tick(widget, {0, 1, 2})
        widget._units_physical_radio.setChecked(True)
        plan = widget._current_plan()
        assert plan.add == () and set(plan.held_back) == {(0, 1), (0, 2)}

        widget._update_into_napari()

        assert len(viewer.layers) == 2, "nothing was added on a footing the group cannot reach"
        assert len({tuple(float(value) for value in layer.scale) for layer in viewer.layers}) == 1
        after = (tuple(float(value) for value in mine.scale), mine.metadata[METADATA_KEY]["coordinate_mode"])
        assert after == before, "the layer named as left alone was moved"
        assert notes and "left alone too" in notes[0], notes[0]

    def test_delete_that_layer_and_the_rest_of_the_group_moves(self, qtbot, monkeypatch) -> None:
        """The escape the message names has to be one that works, and only one does.

        Unticking the channel does not, because the layer is not removed either:
        throwing an array away is worse than writing over it. So the message says
        delete, and this is what makes that true.
        """
        widget, viewer, notes, mine, _theirs = self._with_one_taken_over(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()
        assert not _files.is_lazy(_by_channel(viewer)[1]), "held back while it is there"
        assert any("Delete that layer" in note for note in notes), notes

        viewer.layers.remove(mine)
        widget._update_into_napari()

        assert _files.is_lazy(_by_channel(viewer)[1]), "the group moved once it could"

    def test_unticking_a_taken_over_channel_does_not_delete_it_in_silence(self, qtbot, monkeypatch) -> None:
        """Overwriting their array is refused, and throwing it away is worse.

        Afterwards the button stops offering the removal it will not make, rather
        than leaving the plan asking for it press after press.
        """
        widget, viewer, notes, mine, theirs = self._with_one_taken_over(qtbot, monkeypatch)
        before = len(viewer.layers)

        _tick(widget, {1})
        plan = widget._current_plan()
        assert plan.remove == () and plan.conflict == ((0, 0),), plan.summary()

        widget._update_into_napari()

        assert len(viewer.layers) == before, "nothing went"
        assert mine.data is theirs
        assert any("Delete that layer" in note for note in notes), notes
        assert not any("Untick" in note for note in notes), "unticking is what they just did"
        assert not widget._current_plan(), widget._current_plan().summary()
        assert not widget._update_button.isEnabled(), "the button kept offering a removal it will not make"


class TestANewLayerLandsInItsPlace:
    def test_a_channel_added_back_is_not_at_the_end(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1, 2, 3})
        widget._update_into_napari()
        _tick(widget, {0, 1, 3})
        widget._update_into_napari()
        assert [_channel_of(layer) for layer in user_rows(viewer)] == [0, 1, 3]

        _tick(widget, {0, 1, 2, 3})
        widget._update_into_napari()

        assert [_channel_of(layer) for layer in user_rows(viewer)] == [0, 1, 2, 3]

    def test_a_foreign_layer_does_not_shift_where_ours_goes(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 3})
        widget._update_into_napari()
        viewer.layers.insert(1, Image(np.zeros((4, 6), np.uint16), name="someone elses"))

        _tick(widget, {0, 1, 3})
        widget._update_into_napari()

        ours = [_channel_of(layer) for layer in user_rows(viewer) if METADATA_KEY in (layer.metadata or {})]
        assert ours == [0, 1, 3]


class TestTheGenerationStopsAStaleWrite:
    def test_a_slower_update_that_finishes_second_writes_nothing(self, qtbot, monkeypatch) -> None:
        """A newer Update started while this one was still reading."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        entry = widget._entry()
        before = list(viewer.layers)

        real = widget._prepare_selection

        def overtaken(pairs=None, **kw):
            result = real(pairs, **kw)
            # Somebody pressed Update again while the file was being read.
            entry.generation += 1
            return result

        monkeypatch.setattr(widget, "_prepare_selection", overtaken)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()

        assert list(viewer.layers) == before, "a stale update wrote its layers anyway"

    def test_the_newer_one_is_the_one_that_lands(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()

        _tick(widget, {0, 1, 2})
        widget._update_into_napari()

        assert sorted(_by_channel(viewer)) == [0, 1, 2]
        assert widget._entry().generation >= 2

        _tick(widget, {0, 3})
        widget._update_into_napari()

        assert sorted(_by_channel(viewer)) == [0, 3], "the last press is the one showing"
        assert widget._entry().generation >= 3


class TestRollback:
    def test_a_failure_while_adding_leaves_the_viewer_as_it_was(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        widget._notify = lambda _m: None
        before = list(viewer.layers)
        looks = {_channel_of(layer): _look(layer) for layer in before}

        calls = {"n": 0}
        real_add = type(viewer).add_image

        def fail_on_second(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("napari said no")
            return real_add(self, *args, **kwargs)

        monkeypatch.setattr(type(viewer), "add_image", fail_on_second)
        _tick(widget, {0, 1, 2, 3})
        widget._update_into_napari()

        assert list(viewer.layers) == before, "a failed update left something behind"
        assert {_channel_of(layer): _look(layer) for layer in viewer.layers} == looks

    def test_a_failure_while_swapping_puts_the_old_data_back(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        widget._notify = lambda _m: None
        arrays = {channel: layer.data for channel, layer in _by_channel(viewer).items()}

        real_stamp = widget._stamp_layer
        seen = {"n": 0}

        def fail_on_the_second_swap(layer, spec, load_id, coordinate_mode):
            real_stamp(layer, spec, load_id, coordinate_mode)
            if layer in list(viewer.layers) and _files.is_lazy(layer):
                seen["n"] += 1
                if seen["n"] == 2:
                    raise RuntimeError("napari said no")

        monkeypatch.setattr(widget, "_stamp_layer", fail_on_the_second_swap)
        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()

        for channel, layer in _by_channel(viewer).items():
            assert layer.data is arrays[channel], f"channel {channel} kept the half-applied data"


class TestTheListKnowsAboutEveryLoad:
    def test_a_scripted_open_makes_an_entry_without_the_dock(self, qtbot, monkeypatch) -> None:
        """The entry belongs to the viewer, so a drop with the dock closed counts."""
        from napari_nd2._registry import tickets

        viewer = ViewerModel()
        load_id = "a-load"
        data = [np.zeros((4, 6), np.uint16)]
        tickets.open(viewer, load_id, "/data/dropped.nd2", {"path": "/data/dropped.nd2", "sizes": {"C": 2}}, data)
        layer = viewer.add_image(data[0])

        tickets.offer(viewer, layer)

        listing = for_viewer(viewer)
        assert [entry.name for entry in listing] == ["dropped.nd2"]
        assert listing.current.load_id == load_id
        assert listing.current.selection.channels == (0, 1), "every channel the reader loaded is ticked"
        assert registry.owns(viewer, layer)


class TestThingsThatHappenWhileAnUpdateIsRunning:
    """Prepare-first leaves a window, and these are what can arrive in it."""

    def _loaded(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        widget._notify = lambda _message: None
        return widget, viewer

    def test_a_layer_deleted_mid_update_does_not_break_the_rest(self, qtbot, monkeypatch) -> None:
        """The user deleted one while the file was being read."""
        widget, viewer = self._loaded(qtbot, monkeypatch)
        doomed = _by_channel(viewer)[1]
        real = widget._prepare_selection

        def delete_one_midway(pairs=None, **kw):
            result = real(pairs, **kw)
            viewer.layers.remove(doomed)
            return result

        monkeypatch.setattr(widget, "_prepare_selection", delete_one_midway)
        _tick(widget, {0, 2})  # add channel 2, remove channel 1 which is already gone
        widget._update_into_napari()

        assert sorted(_by_channel(viewer)) == [0, 2], "the rest of the update still happened"
        assert doomed not in list(viewer.layers)

    def test_the_group_emptying_mid_update_does_not_break_it(self, qtbot, monkeypatch) -> None:
        """A stand-in for the viewer being closed, which is what it does to us.

        A real ``viewer.close()`` needs a window and a real napari.Viewer segfaults
        offscreen on this machine, so a close is not driven here. What a close does
        to this code is take every layer away while the file is being read, and
        that is what this does.
        """
        widget, viewer = self._loaded(qtbot, monkeypatch)
        real = widget._prepare_selection

        def empty_it_midway(pairs=None, **kw):
            result = real(pairs, **kw)
            for layer in list(viewer.layers):
                viewer.layers.remove(layer)
            return result

        notes: list[str] = []
        widget._notify = notes.append
        monkeypatch.setattr(widget, "_prepare_selection", empty_it_midway)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()  # must not raise

        # It does what its plan said and does not resurrect what somebody
        # deleted while it was reading. Channel 2 was the only one being added.
        assert sorted(_by_channel(viewer)) == [2]
        monkeypatch.setattr(widget, "_prepare_selection", real)
        widget._update_into_napari()

        assert sorted(_by_channel(viewer)) == [0, 1, 2], "and pressing it again brings the rest back"

    def test_a_layer_deleted_mid_update_is_not_written_to_in_silence(self, qtbot, monkeypatch) -> None:
        """A swap into a removed layer puts pixels where nobody can see them."""
        widget, viewer = self._loaded(qtbot, monkeypatch)
        notes: list[str] = []
        widget._notify = notes.append
        doomed = _by_channel(viewer)[1]
        old = doomed.data
        real = widget._prepare_selection

        def delete_one_midway(pairs=None, **kw):
            result = real(pairs, **kw)
            viewer.layers.remove(doomed)
            return result

        monkeypatch.setattr(widget, "_prepare_selection", delete_one_midway)
        widget._memory_lazy_radio.setChecked(True)  # both channels would swap
        widget._update_into_napari()

        assert doomed.data is old, "new data was written into a layer that had been removed"
        assert notes and "deleted while it was reading" in notes[0], notes
        assert _files.is_lazy(_by_channel(viewer)[0]), "the layer that is still there was updated"


class TestTheButtonAndNotTheFunction:
    """Driven through the widget's own QPushButton.

    A claim about a button is only pinned by pressing the button: driving the apply
    function directly says nothing about what the button is connected to.
    """

    def _counted(self, viewer):
        events = {"inserted": 0, "removed": 0}
        viewer.layers.events.inserted.connect(lambda _e: events.__setitem__("inserted", events["inserted"] + 1))
        viewer.layers.events.removed.connect(lambda _e: events.__setitem__("removed", events["removed"] + 1))
        return events

    def _loaded(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        widget._update_button.click()
        widget._notify = lambda _message: None
        return widget, viewer

    def test_no_change_at_all_touches_nothing(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        events = self._counted(viewer)
        before = [id(layer) for layer in viewer.layers]

        widget._update_button.click()

        assert events == {"inserted": 0, "removed": 0}
        assert [id(layer) for layer in viewer.layers] == before

    def test_unticking_one_channel_removes_exactly_one(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        events = self._counted(viewer)
        kept = {id(layer) for layer in viewer.layers if _channel_of(layer) != 2}

        _tick(widget, {0, 1})
        widget._update_button.click()

        assert events == {"inserted": 0, "removed": 1}
        assert {id(layer) for layer in viewer.layers} == kept, "a layer that was staying was rebuilt"

        # And ticking it back adds exactly one, around the two that stayed.
        events = self._counted(viewer)
        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert events == {"inserted": 1, "removed": 0}
        assert kept <= {id(layer) for layer in viewer.layers}

    def test_a_strategy_change_inserts_and_removes_nothing(self, qtbot, monkeypatch) -> None:
        """It replaces data in place, so the layer list never moves at all."""
        widget, viewer = self._loaded(qtbot, monkeypatch)
        events = self._counted(viewer)
        before = [id(layer) for layer in viewer.layers]

        widget._memory_lazy_radio.setChecked(True)
        widget._update_button.click()

        assert events == {"inserted": 0, "removed": 0}
        assert [id(layer) for layer in viewer.layers] == before
        assert all(_files.is_lazy(layer) for layer in _by_channel(viewer).values())

    def test_switching_position_is_the_one_case_that_replaces_everything(self, qtbot, monkeypatch) -> None:
        """A set of layers that shares nothing with what is there.

        Unticking every loaded position and ticking a different one asks for exactly
        that, so every layer goes and every layer arrives. Adding a position keeps
        the old ones.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes=("P", "C", "Z", "Y", "X"), shape=(3, 4, 3, 8, 8))
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_button.click()
        widget._notify = lambda _message: None
        before = [id(layer) for layer in viewer.layers]
        events = self._counted(viewer)

        widget._position_checkboxes[0].setChecked(False)
        widget._position_checkboxes[1].setChecked(True)
        widget._update_button.click()

        assert events == {"inserted": 2, "removed": 2}
        assert not ({id(layer) for layer in viewer.layers} & set(before)), "a position switch shares nothing"

    def test_adding_a_position_keeps_the_one_already_there(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch, axes=("P", "C", "Z", "Y", "X"), shape=(3, 4, 3, 8, 8))
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_button.click()
        widget._notify = lambda _message: None
        before = {id(layer) for layer in viewer.layers}
        events = self._counted(viewer)

        widget._position_checkboxes[1].setChecked(True)
        widget._update_button.click()

        assert events == {"inserted": 2, "removed": 0}
        assert before <= {id(layer) for layer in viewer.layers}


class TestPreparationOnlyBuildsWhatItWillUse:
    """The pairs handed to preparation are exactly what is being added plus what is
    being replaced, and never what is being kept.
    """

    def test_a_kept_pair_is_never_prepared(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        widget._update_button.click()
        widget._notify = lambda _message: None

        asked: list = []
        real = widget._prepare_selection
        monkeypatch.setattr(
            widget, "_prepare_selection", lambda pairs=None, **kw: (asked.append(pairs), real(pairs, **kw))[1]
        )

        _tick(widget, {0, 1, 2, 3})
        widget._update_button.click()

        assert asked == [((0, 3),)], "preparation was asked for more than the one new layer"
        assert len(viewer.layers) == 4


class TestOneLayerCarriesOneLayersGraph:
    """``np.take`` on a dask array narrows the shape and keeps the graph, and napari
    walks that graph when the layer is inserted, so an unculled per-layer array makes
    the cost of adding one layer scale with the size of the file rather than with the
    layer.
    """

    def _whole(self, positions=4, channels=4, depth=6):
        import dask.array as da

        from napari_nd2._core import split_positions_channels

        whole = da.zeros((positions, depth, channels, 8, 8), chunks=(1, 1, channels, 8, 8), dtype="uint16")
        by_position, _axes = split_positions_channels(whole, ["P", "Z", "C", "Y", "X"])
        return whole, by_position

    def test_a_split_layer_does_not_carry_the_whole_file(self, qtbot, monkeypatch) -> None:
        whole, by_position = self._whole()
        one = by_position[0][0]

        assert len(one.dask) < len(whole.dask), (
            f"one layer's graph has {len(one.dask)} keys against the file's {len(whole.dask)}"
        )

    def test_it_still_computes_the_same_pixels(self, qtbot, monkeypatch) -> None:
        import dask.array as da

        from napari_nd2._core import split_positions_channels

        base = np.arange(2 * 3 * 2 * 4 * 5, dtype=np.uint16).reshape(2, 3, 2, 4, 5)
        whole = da.from_array(base, chunks=(1, 1, 2, 4, 5))
        by_position, _axes = split_positions_channels(whole, ["P", "Z", "C", "Y", "X"])

        for position in range(2):
            for channel in range(2):
                np.testing.assert_array_equal(
                    np.asarray(by_position[position][channel]), base[position, :, channel, :, :]
                )

    def test_anything_that_is_not_a_dask_array_comes_back_unchanged(self) -> None:
        from napari_nd2._core import cull_graph

        block = np.zeros((4, 4), np.uint16)

        assert cull_graph(block) is block


class TestTheDifferenceComparesWhatWasApplied:
    """The parameters that produced an array are not recoverable from the array, so the
    difference compares against a record of what was applied rather than against the
    data.
    """

    def _loaded(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch, axes=("Z", "C", "Y", "X"), shape=(4, 2, 8, 8))
        widget._memory_eager_radio.setChecked(True)
        widget._resample_off_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_button.click()
        widget._notify = lambda _message: None
        return widget, viewer

    def test_a_resample_change_is_a_replace_and_not_nothing(self, qtbot, monkeypatch) -> None:
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        assert not widget._current_plan(), "nothing has changed yet"

        widget._resample_iso_radio.setChecked(True)

        plan = widget._current_plan()
        assert plan, "a resample change is a change"
        assert set(plan.replace) == {(0, 0), (0, 1)}
        assert plan.keep == ()
        assert "reload in place" in plan.summary()
        assert widget._update_button.isEnabled()

        # The other radio on the same comparison line: a strategy change is a replace too.
        widget._resample_off_radio.setChecked(True)
        assert not widget._current_plan(), "back where it started"
        widget._memory_lazy_radio.setChecked(True)

        assert set(widget._current_plan().replace) == {(0, 0), (0, 1)}

    def test_the_resample_change_actually_reaches_the_layers(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        before = {channel: layer.data.shape for channel, layer in _by_channel(viewer).items()}
        objects = dict(_by_channel(viewer))

        widget._resample_iso_radio.setChecked(True)
        widget._update_button.click()

        after = _by_channel(viewer)
        assert {channel: layer.data.shape for channel, layer in after.items()} != before, "the array is the same array"
        for channel, layer in after.items():
            assert layer is objects[channel], "the layer was rebuilt rather than reloaded"

    def test_pressing_it_again_after_a_resample_finds_nothing_to_do(self, qtbot, monkeypatch) -> None:
        """The recipe is written on success, so the second press is a no-op."""
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        widget._resample_iso_radio.setChecked(True)
        widget._update_button.click()

        assert not widget._current_plan(), widget._current_plan().summary()
        assert not widget._update_button.isEnabled()

    def test_a_units_change_alone_is_a_transform_and_reads_no_file(self, qtbot, monkeypatch) -> None:
        """The pixels are right. Only the geometry moves."""
        widget, viewer = self._loaded(qtbot, monkeypatch)
        arrays = {channel: layer.data for channel, layer in _by_channel(viewer).items()}

        widget._units_physical_radio.setChecked(True)

        plan = widget._current_plan()
        assert set(plan.transform) == {(0, 0), (0, 1)}
        assert plan.replace == () and plan.add == () and plan.remove == ()
        assert "rescale without reloading" in plan.summary()

        widget._update_button.click()

        for channel, layer in _by_channel(viewer).items():
            assert layer.data is arrays[channel], "a units change reloaded the pixels"
        assert all(tuple(layer.scale) != (1.0,) * layer.ndim for layer in _by_channel(viewer).values())

    def test_a_timelapse_moves_to_microns_with_t_left_at_one(self, qtbot, monkeypatch) -> None:
        """T has no physical size, and that is not a missing calibration.

        A file with a T or a sample axis stores None for that axis in
        ``physical_scale``, which must not read as "uncalibrated" for the whole
        layer. A four-axis fake with every axis calibrated is the one shape where
        that reading and the right one agree, so this uses five. The µm button and
        Update are two routes to the same state and have to land in the same place.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes=("T", "C", "Z", "Y", "X"), shape=(3, 4, 2, 8, 8))
        _tick(widget, {0, 1})
        widget._update_into_napari()
        stored = viewer.layers[0].metadata["physical_scale"]
        assert stored[0] is None, "the case this is about"
        widget._apply_scale_to_group(physical=True)
        by_button = {c: tuple(float(v) for v in layer.scale) for c, layer in _by_channel(viewer).items()}
        widget._apply_scale_to_group(physical=False)

        widget._units_physical_radio.setChecked(True)
        assert widget._current_plan().transform, "the panel offers the change"
        widget._update_into_napari()

        for layer in _by_channel(viewer).values():
            assert tuple(float(v) for v in layer.scale) == (1.0, 2.0, 0.5, 0.5)
            assert layer.metadata[METADATA_KEY]["coordinate_mode"] == "physical"
            assert registry.recipe_of(viewer, layer).coordinate_mode == "physical"
        by_update = {c: tuple(float(v) for v in layer.scale) for c, layer in _by_channel(viewer).items()}
        assert by_update == by_button, "the two routes to microns drifted apart"

    def test_an_axis_the_file_never_measured_is_refused_whole_and_said(self, qtbot, monkeypatch) -> None:
        """An uncalibrated SPATIAL axis is a real gap.

        Applying microns to the rest would leave one axis in pixels and the others
        in microns, which is a wrong geometry rather than a partial one, so the whole
        group is refused and the refusal is said.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes_calibrated=(True, True, False))
        said: list[str] = []
        widget._notify = said.append
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert viewer.layers[0].metadata["physical_scale"][0] is None, "Z was never measured"
        said.clear()

        widget._units_physical_radio.setChecked(True)
        assert widget._current_plan().transform
        widget._update_into_napari()

        assert said and "no calibration on every spatial axis" in said[0]
        for layer in _by_channel(viewer).values():
            assert tuple(float(v) for v in layer.scale) == (1.0,) * layer.ndim
            assert layer.metadata[METADATA_KEY]["coordinate_mode"] == "pixel"
            assert registry.recipe_of(viewer, layer).coordinate_mode == "pixel", (
                "the recipe claimed a mode nothing applied"
            )
        assert widget._units_pixels_radio.isChecked(), "the panel kept showing a state it did not apply"

    def test_an_add_in_the_same_press_lands_on_the_same_footing(self, qtbot, monkeypatch) -> None:
        """The two halves of one press must not disagree about the coordinate mode.

        `_prepare_selection` snaps the units back to pixels for a file with an
        uncalibrated spatial axis and says why, so `coordinate_mode` reaches the
        commit as "pixel" while the plan was computed for "physical". Half a
        group in microns beside half in pixels is the thing the whole-group rule
        exists to prevent, and a press that says it twice is not much better.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes_calibrated=(True, True, False))
        said: list[str] = []
        widget._notify = said.append
        _tick(widget, {0, 1})
        widget._update_into_napari()
        said.clear()

        widget._units_physical_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        plan = widget._current_plan()
        assert plan.add and plan.transform, plan.summary()
        widget._update_into_napari()

        assert len(said) == 1, said
        assert "in pixels instead" in said[0], said[0]
        assert len(_by_channel(viewer)) == 3
        for layer in _by_channel(viewer).values():
            assert tuple(float(v) for v in layer.scale) == (1.0,) * layer.ndim
            assert layer.metadata[METADATA_KEY]["coordinate_mode"] == "pixel"
            assert registry.recipe_of(viewer, layer).coordinate_mode == "pixel"
        assert not widget._current_plan(), widget._current_plan().summary()

    def test_a_layer_with_no_recipe_stops_the_group(self, qtbot, monkeypatch) -> None:
        """Unknown is not keep, and it is not rebuild either.

        Rebuilding reads whatever is at the path today into a layer named, scaled and
        described by a file nobody can identify, which is the mixture the moved-stamp
        stop refuses for a layer that does have a recipe. The way out is in the line
        under the disabled button, which is where it is read.
        """
        from napari_nd2._registry import registry

        widget, viewer = self._loaded(qtbot, monkeypatch)
        assert not widget._current_plan(), "with recipes, an unchanged selection changes nothing"

        for layer in viewer.layers:
            registry.note_recipe(viewer, layer, None)

        plan = widget._current_plan()
        assert plan.blocked, plan.summary()
        assert "Nothing recorded how 2 of these layers were built" in plan.blocked
        assert "Remove those layers" in plan.blocked
        assert (plan.replace, plan.keep, plan.add, plan.remove) == ((), (), (), ())

        widget._refresh_update_button()

        assert not widget._update_button.isEnabled()
        assert "Remove those layers" in widget._update_preview_label.text()

    def test_and_the_stop_reads_no_file_and_moves_no_layer(self, qtbot, monkeypatch) -> None:
        """Zero file reads and zero viewer mutations, which is what a stop means."""
        from napari_nd2._registry import registry

        widget, viewer = self._loaded(qtbot, monkeypatch)
        for layer in viewer.layers:
            registry.note_recipe(viewer, layer, None)

        before = [(layer, layer.data) for layer in viewer.layers]
        opens: list[str] = []
        original = widget_module.nd2.ND2File
        monkeypatch.setattr(
            widget_module.nd2,
            "ND2File",
            lambda *args, **kwargs: opens.append(args[0] if args else "") or original(*args, **kwargs),
        )
        said: list[str] = []
        widget._notify = said.append

        widget._update_into_napari()

        assert opens == [], "a stop opened the file"
        assert [(layer, layer.data) for layer in viewer.layers] == before, "a stop moved a layer"
        assert said and "Nothing recorded how" in said[0], said

    def test_the_recipe_is_written_only_after_a_successful_apply(self, qtbot, monkeypatch) -> None:
        from napari_nd2._registry import registry

        widget, viewer = self._loaded(qtbot, monkeypatch)
        before = [registry.recipe_of(viewer, layer) for layer in viewer.layers]
        assert all(recipe is not None for recipe in before)

        # The failure has to land in the phase this update actually runs, which
        # is the replace phase: a resample change rebuilds data and adds nothing.
        real_stamp = widget._stamp_layer
        seen = {"n": 0}

        def fail_on_the_second(layer, spec, load_id, coordinate_mode):
            seen["n"] += 1
            if seen["n"] == 2:
                raise RuntimeError("napari said no")
            real_stamp(layer, spec, load_id, coordinate_mode)

        monkeypatch.setattr(widget, "_stamp_layer", fail_on_the_second)
        widget._resample_iso_radio.setChecked(True)
        widget._update_button.click()
        monkeypatch.setattr(widget, "_stamp_layer", real_stamp)

        after = [registry.recipe_of(viewer, layer) for layer in viewer.layers]
        assert after == before, "a failed update wrote a recipe for something it did not apply"


class TestAnUpdateThatWouldNotFitAsksFirst:
    """The question is what the update ALLOCATES on top of what the process already holds.

    The resident layers are not in it: they are pages the process has, and free memory
    is pages nobody has, so counting them would compare the same bytes on both sides.

    It is still a computed bound, so the threshold is a fraction of free memory rather
    than all of it. Half. Measured against tracemalloc through the real apply path, on
    the ten cases the ``UPDATE_PEAK_FRACTION`` table lists, FIVE are within a hundredth,
    three more are within 1.5 percent, and TWO are over, both of them Cubic downsamples
    and both by about 19 percent. The fraction covers what the arithmetic cannot see:
    allocator slack, dask's own scheduling, and the canvas texture.
    """

    def _loaded(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_button.click()
        widget._notify = lambda _message: None
        return widget, viewer

    def test_it_asks_when_the_bound_is_over_half_of_free_memory(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        asked: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: (asked.append(a[2]), widget_module.QMessageBox.StandardButton.Cancel)[1]),
        )
        before = [id(layer) for layer in viewer.layers]

        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert asked, "it went ahead without asking"
        assert "estimated additional peak" in asked[0], asked[0]
        assert [id(layer) for layer in viewer.layers] == before, "Cancel still changed the viewer"

        # And the other answer to the same question.
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: widget_module.QMessageBox.StandardButton.Ok),
        )
        widget._update_button.click()

        assert len(viewer.layers) == 3, "Ok goes ahead"

    def test_cancel_is_the_default_button(self, qtbot, monkeypatch) -> None:
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        captured: list = []

        def spy(*args, **kwargs):
            captured.append(args)
            return widget_module.QMessageBox.StandardButton.Cancel

        monkeypatch.setattr(widget_module.QMessageBox, "warning", staticmethod(spy))
        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert captured[0][-1] is widget_module.QMessageBox.StandardButton.Cancel

    def test_the_threshold_is_half_of_free_and_not_all_of_it(self, qtbot, monkeypatch) -> None:
        """The estimate can fall either side, so it must fire well before free memory runs out."""
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        _tick(widget, {0, 1, 2})
        added = widget._added_by_update(widget._current_plan())
        assert added > 0
        # Comfortably under free memory, and over half of it. A threshold of 1.0
        # would wave this through.
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: int(added / 0.75))
        asked: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: (asked.append(True), widget_module.QMessageBox.StandardButton.Cancel)[1]),
        )

        widget._update_button.click()

        assert asked, "an update holding three quarters of free memory went ahead unasked"

    def test_an_update_that_fits_is_never_asked_about(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("asked about an update that fits")),
        )

        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert len(viewer.layers) == 3

    def test_unknown_free_memory_is_asked_about_rather_than_waved_through(self, qtbot, monkeypatch) -> None:
        """Two figures, one of them missing, is not a reason to spend memory in silence.

        Passing in silence would make an unreadable free-memory figure the one
        condition under which an update of any size goes ahead without a word.
        """
        widget, viewer = self._loaded(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: None)
        asked: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: (asked.append(a[2]), widget_module.QMessageBox.StandardButton.Ok)[1]),
        )

        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert asked, "an eager update went ahead with no reading of free memory"
        assert "could not be read" in asked[0], asked[0]
        assert len(viewer.layers) == 3, "and Ok still goes ahead"

    def test_a_lazy_update_is_asked_about_when_free_memory_cannot_be_read(self, qtbot, monkeypatch) -> None:
        """A lazy update allocates nothing that STAYS, which is not nothing.

        The read is real and it happens on the main thread as napari draws the first
        slice of each position, so it goes through the same admission as any other
        update. With no free-memory reading there is nothing to compare it against,
        and an unreadable figure asks rather than passing in silence.
        """
        widget, viewer = self._loaded(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: None)
        asked: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: asked.append(a[2] if len(a) > 2 else "") or _OK),
        )

        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert asked, "a lazy update passed with free memory unreadable"
        assert len(viewer.layers) == 3

    def test_and_it_is_not_asked_about_when_what_it_reads_comfortably_fits(self, qtbot, monkeypatch) -> None:
        """Which is every ordinary lazy update, and is why this is not noise."""
        widget, viewer = self._loaded(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 64 * 1024**3)
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("asked about a lazy update that fits many times over")),
        )

        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert len(viewer.layers) == 3

    def test_the_resident_layers_are_not_counted_against_free_memory(self, qtbot, monkeypatch) -> None:
        """They are pages the process holds, and free memory is pages nobody holds.

        Three layers loaded, one more added. Free memory is pinned just above
        twice what the one new layer costs, so the addition fits and a sum
        of resident plus new does not. What is charged is the prepare figure and
        never the peak, which is what lets a reload to lazy, a net release, through.
        """
        widget, viewer = self._loaded(qtbot, monkeypatch)
        _tick(widget, {0, 1, 2})
        widget._update_button.click()
        assert len(viewer.layers) == 3

        _tick(widget, {0, 1, 2, 3})
        plan = widget._current_plan()
        added = widget._added_by_update(plan)
        prepare, resident, peak = widget._update_peak_bytes(plan)
        assert resident > 0 and peak == added + resident
        assert resident == sum(int(layer.data.nbytes) for layer in viewer.layers), (
            "the estimate should know what the layers hold"
        )
        assert added == prepare, "the resident layers were charged again"
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: int(added / 0.4))
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("asked about bytes the process already holds")),
        )

        widget._update_button.click()

        assert len(viewer.layers) == 4

    @pytest.mark.parametrize("radio", ["_memory_eager_radio", "_memory_lazy_radio"])
    def test_headless_it_refuses_rather_than_answering_for_the_caller(self, qtbot, monkeypatch, radio) -> None:
        """Hidden rather than faked. A live widget always has a QApplication.

        Patching `QApplication.instance()` to None reaches the branch and certifies
        nothing, because that condition cannot arise from a live widget. Being unshown
        is the half that is real.

        Lazy as well as eager, because this is the one press where a lazy update with
        a readable, small free memory crosses the gate.
        """
        widget, viewer = self._loaded(qtbot, monkeypatch)
        getattr(widget, radio).setChecked(True)
        notes: list = []
        widget._notify = notes.append
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        widget.hide()
        assert not widget.isVisible(), "the panel has to be unaskable for any of this to mean anything"
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("a modal nobody can see was raised at a script")),
        )
        before = [id(layer) for layer in viewer.layers]

        _tick(widget, {0, 1, 2})
        widget._update_button.click()

        assert [id(layer) for layer in viewer.layers] == before
        assert notes and "Nothing was updated" in notes[0], notes

    def test_the_line_says_it_is_an_estimate(self, qtbot, monkeypatch) -> None:
        """Not a floor and not a cap, so it must read as neither.

        The figure reads 19.0 and 18.0 percent OVER on the two Cubic downsamples of
        the nine measured cases and under elsewhere, so "at least" would be false for
        exactly the cases a user acts on. Prepare-first means both copies exist at
        once, which the same line has to say.
        """
        widget, _viewer = self._loaded(qtbot, monkeypatch)

        _tick(widget, {0, 1, 2})

        line = widget._update_preview_label.text()
        assert "Estimated additional peak" in line, line
        assert "at least" not in line, line
        assert "at once" in line, line
        assert "already in memory" in line, line

    def test_a_resample_is_counted_at_the_shape_it_will_produce(self, qtbot, monkeypatch) -> None:
        """Two resample settings rather than one against none.

        The number of layers being prepared is then the same in both and the only
        thing that differs is the shape they will have. Comparing against no resample
        at all confounds the shape with the layer count and passes with the shape term
        removed.
        """
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(False)
        widget._target_y_spin.setValue(16)
        widget._target_x_spin.setValue(16)
        plan = widget._current_plan()
        small = widget._update_peak_bytes(plan)[2]
        assert plan.replace, "both settings have to be reloading the same layers"

        widget._target_y_spin.setValue(64)
        widget._target_x_spin.setValue(64)

        bigger = widget._current_plan()
        assert set(bigger.replace) == set(plan.replace), "the same layers, a different shape"
        assert widget._update_peak_bytes(bigger)[2] > small

    def test_a_cubic_resample_is_counted_with_the_float64_copy_scipy_makes(self, qtbot, monkeypatch) -> None:
        """The widget half of the `prefilter` flag.

        `test_update_peak.py` drives `update_peak` directly, so only this pins the one
        widget call site that passes `prefilter`; without the argument the estimate
        reads 4.79 times under. Held at the same target shape in both, so the only
        thing that differs is the interpolation order.
        """
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(False)
        widget._target_y_spin.setValue(16)
        widget._target_x_spin.setValue(16)
        plan = widget._current_plan()
        assert plan.replace, "something has to be being built for the filter to run over it"
        linear = widget._update_peak_bytes(plan)[2]

        widget._interp_combo.setCurrentText("Cubic")

        cubic = widget._current_plan()
        assert set(cubic.replace) == set(plan.replace), "the same layers, a different order"
        assert widget._update_peak_bytes(cubic)[2] > linear

    def test_and_a_lazy_cubic_resample_is_not(self, qtbot, monkeypatch) -> None:
        """A lazy load resamples nothing, so there is no filter and no copy."""
        widget, _viewer = self._loaded(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(False)
        widget._target_y_spin.setValue(16)
        widget._target_x_spin.setValue(16)
        linear = widget._update_peak_bytes(widget._current_plan())[2]

        widget._interp_combo.setCurrentText("Cubic")

        assert widget._update_peak_bytes(widget._current_plan())[2] == linear


def test_a_lazy_update_is_charged_what_it_reads_and_not_what_it_holds(qtbot, monkeypatch) -> None:
    """Two rules pulling in opposite directions.

    A lazy prepare is a read rather than a retention, so the layers it leaves behind
    must not be charged. The read itself is real, happens on the main thread, and on a
    large-plane file is gigabytes, so it must not be charged at zero either. What the
    admission acts on is therefore the insertion cost, which is per POSITION, and never
    the size of the layers.
    """
    # Proportioned like a real file: a stack of sixteen planes rather than three.
    # At (4, 2, 3, 8, 8) the whole four-position selection is only twelve frames,
    # so a figure counting what each layer keeps of a read lands on the same number
    # as the eager selection and this test stops discriminating.
    widget, viewer = _panel(qtbot, monkeypatch, axes=("P", "C", "Z", "Y", "X"), shape=(4, 2, 16, 16, 16))
    widget._memory_lazy_radio.setChecked(True)
    _tick(widget, {0, 1})
    widget._update_button.click()
    widget._notify = lambda _message: None
    monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 64 * 1024**3)
    monkeypatch.setattr(
        widget_module.QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: pytest.fail("asked about a lazy update that fits many times over")),
    )

    for box in widget._position_checkboxes:
        box.setChecked(True)
    plan = widget._current_plan()
    charged = widget._added_by_update(plan)
    whole_selection = 4 * 2 * 16 * 16 * 16 * 2

    assert 0 < charged < whole_selection, f"charged {charged} against a selection of {whole_selection}"

    widget._update_button.click()

    assert len(viewer.layers) == 8
    assert "Estimated additional peak" in widget._update_preview_label.text() or not widget._current_plan()


class TestAFileReplacedUnderTheLayers:
    """Old metadata plus new pixels is the mixture nothing else here allows.

    Putting every staying pair in "replace" produces exactly that: layers named,
    scaled and described by one file, holding another file's pixels. It is a
    source-changed outcome instead, and it stops the group.
    """

    def _loaded_then_replaced(self, qtbot, monkeypatch, tmp_path):
        """Load, then put a different file at the same path and re-read it."""
        widget, viewer = _panel(qtbot, monkeypatch)
        path = tmp_path / "sample.nd2"
        path.write_bytes(b"the file that was there when these layers were read")
        widget.set_path(str(path))
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert len(viewer.layers) == 2

        path.write_bytes(b"a different file, at the same path, of a different length entirely")
        widget._read_metadata(str(path))
        return widget, viewer

    def test_it_stops_the_whole_group_rather_than_reloading_pair_by_pair(self, qtbot, monkeypatch, tmp_path) -> None:
        widget, viewer = self._loaded_then_replaced(qtbot, monkeypatch, tmp_path)

        plan = widget._current_plan()

        assert plan.blocked, plan.summary()
        assert plan.replace == (), "a pair-by-pair reload is the defect"
        assert not widget._update_button.isEnabled()

        # A press on the blocked plan says which way out there is, and touches nothing.
        notes: list[str] = []
        widget._notify = notes.append
        widget._apply_update()

        assert notes and "not the one" in notes[0], notes
        assert "Press Open" in notes[0], notes
        assert len(viewer.layers) == 2, "and nothing was touched"

    def test_opening_it_again_is_a_way_out_that_works(self, qtbot, monkeypatch, tmp_path) -> None:
        """The escape has to be one the user can actually take."""
        widget, _viewer = _panel(qtbot, monkeypatch)
        path = tmp_path / "sample.nd2"
        path.write_bytes(b"never read, the ND2File class is a stand-in")
        widget.set_path(str(path))
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        stale = widget._entry()
        path.write_bytes(b"a different file, at the same path, of a different length entirely")
        widget._read_metadata(str(path))
        assert widget._current_plan().blocked

        widget._open_typed_path()

        assert widget._entry() is not stale, "a second row, for the file that is there now"
        assert not widget._current_plan().blocked
        assert stale.load_id != widget._entry().load_id

    def test_removing_the_stale_layers_is_the_other_way_out(self, qtbot, monkeypatch, tmp_path) -> None:
        widget, viewer = self._loaded_then_replaced(qtbot, monkeypatch, tmp_path)

        for layer in list(viewer.layers):
            viewer.layers.remove(layer)

        # The re-read put every channel back on the tick list, which is what
        # reading a file does. What matters is that nothing is blocked and every
        # pair is an add rather than a reload of a layer that is not there.
        plan = widget._current_plan()
        assert not plan.blocked
        assert plan.replace == () and plan.transform == ()
        assert {(0, 0), (0, 1)} <= set(plan.add)


class TestResamplingIsEagerOnly:
    """It applies to an eager read and to nothing else, so say so."""

    def test_asking_for_a_resample_under_auto_resolves_eager_and_says_why(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 30)

        widget._resample_iso_radio.setChecked(True)

        strategy = widget.resolve_strategy()
        assert strategy.mode == "eager"
        assert "only applied to an eager read" in strategy.reason

    def test_and_that_eager_load_goes_through_the_memory_check(self, qtbot, monkeypatch) -> None:
        """Auto reaching eager by this door must not walk past Auto's own rule.

        Plain Auto never asks: its own rule refuses eager above half of free, so
        the guard reads False until a resample is asked for.
        """
        widget, _viewer = _panel(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        assert widget._memory_auto_radio.isChecked() is True
        assert widget.resolve_strategy().mode == "lazy"
        assert widget._forced_eager_over_budget() is False, "plain Auto cannot reach the dialog"

        widget._resample_iso_radio.setChecked(True)

        assert widget.resolve_strategy().mode == "eager"
        assert widget._forced_eager_over_budget() is True

    def test_a_load_that_resolved_lazy_records_no_resample(self, qtbot, monkeypatch) -> None:
        """The recipe must describe what happened, not what a radio was set to."""
        from napari_nd2._registry import registry

        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        widget._resample_iso_radio.setChecked(True)
        _tick(widget, {0, 1})

        widget._update_into_napari()

        assert len(viewer.layers) == 2
        for layer in viewer.layers:
            recipe = registry.recipe_of(viewer, layer)
            assert recipe.strategy == "lazy"
            assert recipe.resample == ("off",), "a lazy layer was never interpolated"
        assert not widget._current_plan(), "and the panel does not then offer to reload it"


class TestAutoIsOneDecisionPerLoadAndNotOnePerPress:
    """Auto compares the eager size of the SELECTION against half of free memory, so a
    selection that shrinks can cross the threshold the other way.

    The recipes record the strategy each layer was built with, so the answer that
    counts is the one given when the group was loaded rather than one recomputed on a
    question the user has not asked again.
    """

    def _ten_positions(self, qtbot, monkeypatch, free):
        widget, viewer = _panel(
            qtbot,
            monkeypatch,
            axes=("P", "C", "Z", "Y", "X"),
            shape=(10, 8, 2, 20, 20),
            channels=("c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"),
        )
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: free)
        widget._confirm_update_peak = lambda _plan: True
        widget._confirm_eager_over_budget = lambda: True
        return widget, viewer

    def _positions(self, widget, wanted):
        for index, box in enumerate(widget._position_checkboxes):
            box.setChecked(index in wanted)

    def test_a_smaller_selection_does_not_rebuild_what_survives_it(self, qtbot, monkeypatch) -> None:
        per_layer = 2 * 20 * 20 * 2
        # Chosen so that sixteen layers are over half of free and eight are under.
        widget, viewer = self._ten_positions(qtbot, monkeypatch, int(per_layer * 12 / 0.5))
        _tick(widget, set(range(8)))
        self._positions(widget, {0})
        widget._update_into_napari()
        assert widget.resolve_strategy().mode == "eager"
        assert "the answer it gave when these layers were loaded" in widget._strategy_label.text()

        self._positions(widget, {0, 2})
        widget._update_into_napari()
        assert len(viewer.layers) == 16

        self._positions(widget, {2})
        plan = widget._current_plan()

        assert plan.replace == (), plan.summary()
        assert len(plan.remove) == 8
        assert len(plan.keep) == 8

    def test_a_resample_is_never_overridden_by_it_either(self, qtbot, monkeypatch) -> None:
        """Only an eager read resamples, so asking for one outranks a lazy answer."""
        per_layer = 2 * 20 * 20 * 2
        widget, _viewer = self._ten_positions(qtbot, monkeypatch, per_layer * 2)
        _tick(widget, {0, 1})
        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()
        widget._memory_auto_radio.setChecked(True)
        assert widget.resolve_strategy().mode == "lazy"

        widget._resample_iso_radio.setChecked(True)

        assert widget.resolve_strategy().mode == "eager"

    def test_the_question_is_open_again_once_the_layers_are_gone(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._ten_positions(qtbot, monkeypatch, 1 << 40)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        free = widget_module.available_ram_bytes()
        assert widget._auto_already_answered(widget._estimate_data_bytes(), free) == "eager"

        for layer in list(viewer.layers):
            viewer.layers.remove(layer)

        assert widget._auto_already_answered(widget._estimate_data_bytes(), free) == ""

    def test_an_explicit_load_puts_its_own_answer_on_the_row(self, qtbot, monkeypatch) -> None:
        """The row records what the group IS, whatever radio decided it."""
        widget, viewer = self._ten_positions(qtbot, monkeypatch, 1 << 40)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert widget._entry().resolved_memory == "eager"

        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()
        assert all(_files.is_lazy(layer) for layer in viewer.layers)

        assert widget._entry().resolved_memory == "lazy"
        widget._memory_auto_radio.setChecked(True)
        assert widget.resolve_strategy().mode == "lazy"
        assert not widget._current_plan(), widget._current_plan().summary()

    def test_a_remembered_eager_answer_never_outranks_the_size_rule(self, qtbot, monkeypatch) -> None:
        """A tie-breaker inside Auto's own band, not a way past it.

        `_forced_eager_over_budget` fires only above ALL of free memory and Auto's own
        rule refuses eager above half, so there is a band between the two that no
        dialog covers and the size rule has to answer in.
        """
        per_layer = 2 * 20 * 20 * 2
        widget, _viewer = self._ten_positions(qtbot, monkeypatch, per_layer * 8)
        _tick(widget, {0, 1})
        self._positions(widget, {0})
        widget._update_into_napari()
        assert widget._entry().resolved_memory == "eager"

        # Six layers, over half of free and under all of it: the band no dialog covers.
        _tick(widget, {0, 1, 2, 3, 4, 5})
        assert widget._forced_eager_over_budget() is False, "the band the guard cannot see"
        assert widget.resolve_strategy().mode == "lazy", "so the size rule has to answer instead"

        # Nor when free memory cannot be read, the other operand of the same line.
        _tick(widget, {0, 1})
        assert widget.resolve_strategy().mode == "eager", "the remembered answer, inside its band"
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: None)

        assert widget.resolve_strategy().mode == "lazy"
        assert "free memory unknown" in widget.resolve_strategy().reason

    def test_a_remembered_lazy_answer_stands_whatever_the_reading(self, qtbot, monkeypatch) -> None:
        """Lazy cannot exhaust anything, so there is nothing to guard it against."""
        per_layer = 2 * 20 * 20 * 2
        widget, _viewer = self._ten_positions(qtbot, monkeypatch, per_layer * 2)
        _tick(widget, {0, 1})
        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()
        widget._memory_auto_radio.setChecked(True)
        assert widget._entry().resolved_memory == "lazy"

        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)

        assert widget.resolve_strategy().mode == "lazy"
        assert "the answer it gave" in widget.resolve_strategy().reason


class TestTheAnswerIsReadOffTheLayersThisPluginBuilt:
    """Somebody else's array is not an answer this plugin ever gave.

    The remembered answer is measured off the group as it stands, and the group can
    hold a layer whose array somebody replaced in the console. `layer.data =
    np.full(...)` puts a numpy array on a lazy group, and that layer must not be read
    as evidence the group is eager.
    """

    def test_a_taken_over_layer_does_not_make_a_lazy_group_eager(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._notify = lambda _message: None
        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()
        assert widget._entry().resolved_memory == "lazy"
        mine = _by_channel(viewer)[0]

        mine.data = np.full(np.asarray(mine.data).shape, 7, np.uint16)
        _tick(widget, {0, 2})
        widget._memory_eager_radio.setChecked(True)
        plan = widget._current_plan()
        assert plan.conflict and plan.held_back and plan.remove, "the shape this is about"
        widget._update_into_napari()

        assert all(_files.is_lazy(layer) for c, layer in _by_channel(viewer).items() if c != 0)
        assert widget._entry().resolved_memory == "lazy", "somebody else's array answered for the group"

        # The reason line is read off that value, so it must not claim it either.
        widget._memory_auto_radio.setChecked(True)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)

        assert widget.resolve_strategy().mode == "lazy", widget.resolve_strategy().reason
        assert "the answer it gave" in widget.resolve_strategy().reason


class TestTheAnswerIsReadOffWhatThePressLeftBehind:
    """A layer this press is deleting does not get to answer for the group.

    The reading has to sit BELOW the removal loop, or every layer the press is about
    to take out still votes. `all(is_lazy)` is one-directional, so only an eager
    contaminant misfires, and it misfires toward eager: one press that unticks an
    eager channel and switches Memory to Lazy would leave a group that is entirely
    lazy remembering "eager", and the next Auto load reads that back.

    A T axis, because it is the case where the remembered answer is the whole
    difference. Auto's own rule says lazy for a timelapse, and eager fits inside the
    band a remembered eager answer is allowed to stand in, so the group is pulled into
    memory by the memory and by nothing else.
    """

    def _timelapse(self, qtbot, monkeypatch):
        widget, viewer = _panel(
            qtbot,
            monkeypatch,
            axes=("T", "C", "Z", "Y", "X"),
            shape=(3, 4, 2, 8, 8),
        )
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)
        return widget, viewer

    def test_a_layer_this_press_deletes_does_not_answer_for_the_group(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._timelapse(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert widget._entry().resolved_memory == "eager"

        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {0})
        plan = widget._current_plan()
        assert plan.replace and plan.remove, "one press that rebuilds one layer and deletes the other"
        widget._update_into_napari()

        assert [_files.is_lazy(layer) for layer in _by_channel(viewer).values()] == [True]
        assert widget._entry().resolved_memory == "lazy", "the deleted layer answered for the group"

        # The consequence, which is what makes it more than a stale field: the
        # next Auto load is not pulled into memory by it.
        widget._memory_auto_radio.setChecked(True)
        assert widget.resolve_strategy().mode == "lazy", widget.resolve_strategy().reason
        _tick(widget, {0, 1})
        widget._update_into_napari()

        assert all(_files.is_lazy(layer) for layer in _by_channel(viewer).values())
        assert not [layer for layer in viewer.layers if isinstance(layer.data, np.ndarray)]

    def test_a_press_that_leaves_nothing_of_its_own_leaves_no_answer_at_all(self, qtbot, monkeypatch) -> None:
        """`all()` over nothing is True, and a group with nothing left is not lazy.

        The reading is filtered twice over and both filters can empty it. Unticking
        every channel cannot: the plan refuses a press with no channel in it. What can
        is a press whose one surviving layer is one somebody took over in the console.
        """
        widget, viewer = self._timelapse(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert widget._entry().resolved_memory == "eager"

        mine = _by_channel(viewer)[0]
        mine.data = np.full(np.asarray(mine.data).shape, 7, np.uint16)
        _tick(widget, {0})
        plan = widget._current_plan()
        assert plan.conflict and plan.remove, "the one layer left over is not this plugin's"
        widget._update_into_napari()

        assert sorted(_by_channel(viewer)) == [0]
        assert widget._entry().resolved_memory == "", "it answered off the layer it had just deleted"


class TestWhatThePressReportsOnEveryExit:
    """A press that raises, refuses, rolls back or comes back short still has to leave
    the bookkeeping right and say what it did.
    """

    def test_a_raising_notification_does_not_put_the_stale_answer_back(self, qtbot, monkeypatch) -> None:
        """`_notify` calls into napari's logger and can raise.

        The write that records the group's strategy sits between the removal loop and
        the notifications, so anything raising there cannot leave the group remembering
        the answer it had before the press.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes=("T", "C", "Z", "Y", "X"), shape=(3, 4, 2, 8, 8))
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert widget._entry().resolved_memory == "eager"

        # The takeover arrives DURING the read, which is the only way a pair the
        # plan put in `remove` reaches the commit as `data_replaced` and lands in
        # `kept_back`. It is the window the removal loop's own re-check exists for.
        real = widget._prepare_selection

        def take_it_over_midway(*args, **kwargs):
            result = real(*args, **kwargs)
            doomed = _by_channel(viewer)[0]
            doomed.data = np.full(np.asarray(doomed.data).shape, 7, np.uint16)
            return result

        monkeypatch.setattr(widget, "_prepare_selection", take_it_over_midway)

        def explodes(_message):
            raise RuntimeError("handler exploded")

        widget._notify = explodes
        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {1})
        plan = widget._current_plan()
        assert plan.replace and plan.remove and not plan.conflict, plan.summary()
        with contextlib.suppress(Exception):
            widget._update_into_napari()

        assert [_files.is_lazy(layer) for _c, layer in sorted(_by_channel(viewer).items())] == [False, True]
        assert widget._entry().resolved_memory == "lazy", "the raising notification skipped the write"

    def test_a_press_that_removed_a_layer_does_not_say_nothing_was_changed(self, qtbot, monkeypatch) -> None:
        """A remove beside a transform prepares nothing.

        `_prepare_selection` is never called and never snaps the units, so the refusal
        fires after the layer is already gone. It is not the only sentence the press
        owes, and it cannot be the one that says nothing was changed.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes_calibrated=(True, True, False))
        said: list[str] = []
        widget._notify = said.append
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()
        said.clear()

        widget._units_physical_radio.setChecked(True)
        _tick(widget, {0, 1})
        plan = widget._current_plan()
        assert plan.remove and plan.transform and not plan.add, plan.summary()
        before = len(viewer.layers)
        widget._update_into_napari()

        assert len(viewer.layers) == before - 1, "the press has to remove one for this to test anything"
        assert said, "the press said nothing at all"
        joined = " ".join(said)
        assert "Nothing was changed." not in joined, joined
        assert "1 removed" in joined, joined

    def test_a_refused_untick_is_still_told_when_the_press_raises(self, qtbot, monkeypatch) -> None:
        """The refusal has to survive every exception path.

        Holding the sentence for an outcome is a way to lose it: anything raising
        between the build and the four exits drops it, and a file that cannot be read
        lazily raises out of the slot on purpose.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        notes: list[str] = []
        widget._notify = notes.append
        taken = _by_channel(viewer)[0]
        taken.data = np.zeros_like(np.asarray(taken.data))

        def explodes(*_args, **_kwargs):
            raise RuntimeError("the read went away")

        monkeypatch.setattr(widget, "_prepare_selection", explodes)
        _tick(widget, {1, 2})
        with pytest.raises(RuntimeError):
            widget._apply_update()

        said = " ".join(notes)
        assert "Delete" in said, said
        assert "Unticking did not take" in said, said
        assert "Nothing else was changed either" in said, said

    def test_a_refused_transform_is_not_a_press_that_went_through(self, qtbot, monkeypatch) -> None:
        """The plan named those pairs and the press did not act on them.

        A press whose only remaining work is refused has not gone through. The same
        rule as a short read.
        """
        widget, viewer = _panel(qtbot, monkeypatch, axes_calibrated=(True, True, False))
        said: list[str] = []
        widget._notify = said.append
        _tick(widget, {0, 1})
        widget._update_into_napari()
        said.clear()

        widget._units_physical_radio.setChecked(True)
        plan = widget._current_plan()
        assert plan.transform and not plan.add and not plan.remove, plan.summary()
        outcome = widget._commit_update(
            widget._entry(), plan, [], "physical", widget._entry().loaded_pairs(viewer), widget._entry().generation
        )

        assert outcome is False, "a press that acted on nothing the plan named did not go through"

    def test_a_read_that_comes_back_short_does_not_claim_the_rest_was_done(self, qtbot, monkeypatch) -> None:
        """`_prepare_selection` can come back without a pair the plan named, having said so.

        The add loop then finds no spec and adds nothing, so the press must not report
        that everything else was done one line after the panel said only some of the
        layers could be read.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        notes: list[str] = []
        widget._notify = notes.append
        taken = _by_channel(viewer)[0]
        taken.data = np.zeros_like(np.asarray(taken.data))
        real = widget._prepare_selection

        def comes_back_empty(*args, **kwargs):
            _planned, mode = real(*args, **kwargs)
            return [], mode

        monkeypatch.setattr(widget, "_prepare_selection", comes_back_empty)
        before = len(viewer.layers)
        _tick(widget, {1, 2})
        widget._update_into_napari()

        assert len(viewer.layers) == before, "nothing was added, which is the shape this is about"
        said = " ".join(notes)
        assert "Everything else this update asked for was done" not in said, said
        assert "Nothing else was changed either" in said, said


class TestOneDialogPerPress:
    """Two dialogs quoting two different figures for one press."""

    def test_an_update_that_asks_its_own_question_does_not_ask_the_load_one_too(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        widget._notify = lambda _message: None
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        raised: list[str] = []
        monkeypatch.setattr(widget, "_confirm_update_peak", lambda _plan: (raised.append("update-peak"), True)[1])
        monkeypatch.setattr(widget, "_confirm_eager_over_budget", lambda: (raised.append("eager-over-budget"), True)[1])

        _tick(widget, {0, 1, 2})
        widget._update_into_napari()

        assert raised == ["update-peak"], raised

        # The skip belongs to the caller that already asked, not to the method:
        # a load through the same panel still asks its own.
        raised.clear()
        widget._prepare_selection()

        assert raised == ["eager-over-budget"], raised


def test_a_headless_refusal_reaches_the_log(qtbot, monkeypatch, caplog) -> None:
    """Outside napari's Qt layer show_info prints on neither stream.

    Without the log, every refusal this panel makes headless reaches a script by no
    route at all, including the ones that exist to explain why nothing was loaded.
    """
    import logging

    widget, _viewer = _panel(qtbot, monkeypatch)

    with caplog.at_level(logging.INFO, logger="napari_nd2"):
        # The real method. The panel fixture replaces it, which is how a test
        # reads what was said, and it is the method itself under test here.
        ND2ReaderWidget._notify(widget, "nothing was updated, and here is why")

    assert any("nothing was updated" in record.getMessage() for record in caplog.records), caplog.records


class TestWhatIsRecordedIsWhatWasBuilt:
    """Preparation can fall back to an eager read after a lazy one fails.

    The mode resolved before it started is then not the mode that was built, and
    a recipe recording the wrong one keeps an eager array for ever behind a
    strategy line that calls the group lazy.
    """

    def test_a_fallback_to_eager_is_recorded_as_eager(self, qtbot, monkeypatch) -> None:
        from napari_nd2._registry import registry

        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        assert all(_files.is_lazy(layer) for layer in viewer.layers)
        assert widget._entry().resolved_memory == "lazy"

        # to_dask raises from here on, which is the one thing the panel cannot
        # see before it starts reading.
        def no_lazy(self, *args, **kwargs):
            raise RuntimeError("this file cannot be read lazily")

        monkeypatch.setattr(widget_module.nd2.ND2File, "to_dask", no_lazy)
        widget._confirm_eager_after_lazy_failure = lambda _bytes: True
        widget._confirm_eager_over_budget = lambda: True
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()

        built = _by_channel(viewer)[2]
        assert not _files.is_lazy(built), "the fallback read it eagerly"
        assert registry.recipe_of(viewer, built).strategy == "eager"
        assert widget._entry().resolved_memory == "eager", "the group is not lazy any more"

        # The point of recording it: the difference can then see which layer is
        # which. The two still lazy are the ones out of step and the eager one is
        # the one to keep.
        assert widget.resolve_strategy().mode == "eager", "the file cannot be read lazily any more"
        plan = widget._current_plan()
        assert set(plan.replace) == {(0, 0), (0, 1)}, plan.summary()
        assert plan.keep == ((0, 2),), "the one the fallback already read eagerly"

    def test_a_press_that_changes_nothing_records_nothing_new(self, qtbot, monkeypatch) -> None:
        """A held-back press builds no layer, so it cannot have moved the group."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()
        widget._notify = lambda _message: None
        taken = _by_channel(viewer)[0]
        taken.data = np.zeros_like(np.asarray(taken.data))

        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()

        assert widget._entry().resolved_memory == "eager", "nothing was built lazily"
        assert not any(_files.is_lazy(layer) for layer in viewer.layers)


class TestTheResampleQuestionOnAFileWithNoZ:
    """The three spin boxes are Z, Y and X whatever the file's axes are.

    Both rows, because a targets-against-raw-shape comparison agrees by accident on
    the Z file and only the no-Z row can discriminate.
    """

    _FILES = (
        pytest.param(("C", "Z", "Y", "X"), (4, 3, 8, 8), ["Z", "Y", "X"], id="z-file"),
        pytest.param(("C", "T", "Y", "X"), (4, 5, 8, 8), ["T", "Y", "X"], id="no-z"),
    )

    def _file(self, qtbot, monkeypatch, axes, shape):
        widget, viewer = _panel(qtbot, monkeypatch, axes=axes, shape=shape)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)
        return widget, viewer

    @pytest.mark.parametrize(("axes", "shape", "array_axes"), _FILES)
    def test_one_click_on_custom_changing_nothing_is_not_a_resample(
        self, qtbot, monkeypatch, axes, shape, array_axes
    ) -> None:
        """The spin boxes are prefilled with the file's own shape when it is read.

        One click on Custom that changes nothing must not flip Auto to eager for an
        interpolation that would never run, nor offer to reload the whole group into
        memory to do it.
        """
        widget, _viewer = self._file(qtbot, monkeypatch, axes, shape)
        assert widget._array_axes() == array_axes
        monkeypatch.setattr(widget, "_estimate_data_bytes", lambda: 1 << 39)
        _tick(widget, {0, 1})
        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()
        widget._memory_auto_radio.setChecked(True)
        assert widget.resolve_strategy().mode == "lazy"

        widget._resample_custom_radio.setChecked(True)

        assert widget._resample_asked() is False, "the zoom factors are all exactly one"
        assert widget.resolve_strategy().mode == "lazy"
        assert not widget._current_plan(), widget._current_plan().summary()

    @pytest.mark.parametrize(("axes", "shape", "array_axes"), _FILES)
    def test_and_a_target_that_does_move_it_still_is(self, qtbot, monkeypatch, axes, shape, array_axes) -> None:
        widget, _viewer = self._file(qtbot, monkeypatch, axes, shape)
        assert widget._array_axes() == array_axes
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(False)

        widget._target_y_spin.setValue(4)

        assert widget._resample_asked() is True
        assert widget.resolve_strategy().mode == "eager"


class TestWhatARecipeRecordsForAnUnchangedCustom:
    """One intent, one value: what a recipe RECORDS and what flips Auto to eager have to
    agree.

    `normalise_resample` decides what is recorded. Comparing the three spin boxes
    against the last three entries of the file's own shape matches for no setting at
    all on a file whose per-layer axes are not (Z, Y, X), so a harmless click would read
    as a difference and offer to rebuild every layer of the group.
    """

    def _loaded(self, qtbot, monkeypatch, axes, shape):
        widget, viewer = _panel(qtbot, monkeypatch, axes=axes, shape=shape)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1 << 40)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        return widget, viewer

    @pytest.mark.parametrize(
        ("axes", "shape"),
        [
            pytest.param(("C", "T", "Y", "X"), (4, 5, 8, 8), id="no-z"),
            # The Z file, where a raw-shape comparison agrees by accident, kept
            # as the control.
            pytest.param(("Z", "C", "Y", "X"), (4, 2, 8, 8), id="z-file"),
        ],
    )
    def test_one_click_on_custom_offers_to_reload_nothing(self, qtbot, monkeypatch, axes, shape) -> None:
        widget, _viewer = self._loaded(qtbot, monkeypatch, axes, shape)
        assert "already matches" in widget._update_preview_label.text()

        widget._resample_custom_radio.setChecked(True)

        plan = widget._current_plan()
        assert not plan.replace, widget._update_preview_label.text()
        assert "already matches" in widget._update_preview_label.text()

        # And a target that does move it still does.
        widget._keep_ratio_checkbox.setChecked(False)
        widget._target_y_spin.setValue(4)

        assert widget._current_plan().replace, widget._update_preview_label.text()


class TestARefusedUntickSaysWhatDoesWork:
    """An unticked layer somebody has taken over, in a press that also has other work.

    That branch has to name the way out: the channel stays, so the user has to be told
    that deleting is the route and why unticking is not.
    """

    def _taken_over(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        notes: list = []
        widget._notify = notes.append
        taken = _by_channel(viewer)[0]
        taken.data = np.zeros_like(np.asarray(taken.data))
        return widget, viewer, notes

    def test_unticking_it_beside_an_add_names_deleting(self, qtbot, monkeypatch) -> None:
        widget, viewer, notes = self._taken_over(qtbot, monkeypatch)

        _tick(widget, {1, 2})
        widget._update_into_napari()

        assert notes, "the press said nothing at all"
        said = " ".join(notes)
        assert "Delete" in said, said
        assert "Unticking did not take" in said, said
        assert 0 in _by_channel(viewer), "the array was thrown away after all"
        assert 2 in _by_channel(viewer), "the rest of the press did not go through"

    def test_a_held_back_layer_is_counted_once(self, qtbot, monkeypatch) -> None:
        """It is in `keep` so the apply leaves it alone, and named again after."""
        widget, viewer, _notes = self._taken_over(qtbot, monkeypatch)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()
        assert len(_by_channel(viewer)) == 3

        widget._memory_lazy_radio.setChecked(True)
        _tick(widget, {0, 1})

        plan = widget._current_plan()
        assert plan.held_back and plan.remove, "the shape this is about"
        assert "untouched" not in plan.summary(), plan.summary()

    def test_a_cancelled_press_does_not_claim_the_rest_was_done(self, qtbot, monkeypatch) -> None:
        """The sentence must not be emitted before the gate, the read and the commit.

        Cancel the memory confirmation and the user would be told everything else was
        done while nothing was. The panel is hidden, which is the refusal branch and
        the same decision a Cancel makes, and the layer count says the press really did
        nothing.
        """
        widget, viewer, notes = self._taken_over(qtbot, monkeypatch)
        before = [id(layer) for layer in viewer.layers]
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        widget.hide()
        # A broken guard must FAIL here, not hang: without this the test reaches a
        # real modal and never terminates.
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("a modal nobody can see was raised at a script")),
        )

        _tick(widget, {1, 2})
        widget._update_into_napari()

        said = " ".join(notes)
        assert [id(layer) for layer in viewer.layers] == before, "the press applied something after all"
        assert "Nothing was updated" in said, said
        assert "Everything else this update asked for was done" not in said, said
        assert "Nothing else was changed either" in said, said

    def test_a_rolled_back_press_does_not_claim_it_either(self, qtbot, monkeypatch) -> None:
        """One press must not say it was done and then say the viewer is as it was."""
        widget, viewer, notes = self._taken_over(qtbot, monkeypatch)
        before = [id(layer) for layer in viewer.layers]

        def fail_once_the_layer_is_in(*_args, **_kwargs):
            # After `added.append`, so the rollback has something to take back.
            raise RuntimeError("disk went away")

        monkeypatch.setattr(widget, "_recipe_for", fail_once_the_layer_is_in)

        _tick(widget, {1, 2})
        widget._update_into_napari()

        said = " ".join(notes)
        assert [id(layer) for layer in viewer.layers] == before, "the rollback did not put it back"
        assert "so the viewer is as it was" in said, said
        assert "Everything else this update asked for was done" not in said, said
        rolled_back = next(n for n in notes if "viewer is as it was" in n)
        the_rest = next(n for n in notes if "Nothing else was changed either" in n)
        assert notes.index(rolled_back) < notes.index(the_rest), "the outcome has to be known before it is described"


class TestTheWayOutIsWhereItCanBeRead:
    """The advice belongs in the line under the button, not in a notification behind a
    button that is disabled.
    """

    def _stuck(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        widget._notify = lambda _message: None
        taken = _by_channel(viewer)[0]
        taken.data = np.zeros_like(np.asarray(taken.data))
        widget._memory_lazy_radio.setChecked(True)
        return widget, viewer, taken

    def test_the_line_under_a_disabled_button_says_what_to_do(self, qtbot, monkeypatch) -> None:
        widget, _viewer, _taken = self._stuck(qtbot, monkeypatch)

        assert not widget._update_button.isEnabled()
        text = widget._update_preview_label.text()
        assert "Delete" in text, text
        assert "would be reloaded or rescaled with them" in text, text

    def test_the_preview_follows_a_deletion_that_has_nothing_to_do_with_a_conflict(self, qtbot, monkeypatch) -> None:
        """The panel listens to the layer list, so a deletion refreshes the preview.

        The same listener is the escape the disabled button's line names: a held-back
        plan turns pressable when the layer that held it back is deleted, without
        touching an unrelated control.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1, 2})
        widget._update_into_napari()
        assert "already matches" in widget._update_preview_label.text()

        viewer.layers.remove(_by_channel(viewer)[1])

        assert "to add" in widget._update_preview_label.text(), widget._update_preview_label.text()
        assert widget._update_button.isEnabled()

        # And the deletion of a layer somebody took over, which is the way out
        # the disabled button's line names.
        taken = _by_channel(viewer)[0]
        taken.data = np.zeros_like(np.asarray(taken.data))
        widget._memory_lazy_radio.setChecked(True)
        assert not widget._update_button.isEnabled()
        assert "Delete" in widget._update_preview_label.text(), widget._update_preview_label.text()

        viewer.layers.remove(taken)

        assert widget._update_button.isEnabled(), widget._update_preview_label.text()
        assert "Delete" not in widget._update_preview_label.text()

    def test_a_layer_taken_over_while_the_file_was_read_is_not_rescaled(self, qtbot, monkeypatch) -> None:
        """The plan cannot see a takeover that arrives after it, so the apply refuses it.

        The transform phase walks the whole group, so without that refusal it moves the
        geometry and rewrites the record of an array the same press has just declared is
        not its to touch, while saying in the same breath that it was left alone.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        widget._notify = lambda _message: None
        doomed = _by_channel(viewer)[0]
        before = (tuple(float(v) for v in doomed.scale), doomed.metadata[METADATA_KEY]["coordinate_mode"])
        real = widget._prepare_selection

        def take_it_over_midway(pairs=None, **kw):
            result = real(pairs, **kw)
            doomed.data = np.zeros_like(np.asarray(doomed.data))
            return result

        monkeypatch.setattr(widget, "_prepare_selection", take_it_over_midway)
        # An add as well as the units change, because a transform on its own
        # prepares nothing and so has no window for a takeover to arrive in.
        _tick(widget, {0, 1, 2})
        widget._units_physical_radio.setChecked(True)
        plan = widget._current_plan()
        assert plan.add and plan.transform, plan.summary()
        widget._update_into_napari()

        after = (tuple(float(v) for v in doomed.scale), doomed.metadata[METADATA_KEY]["coordinate_mode"])
        assert after == before, "their layer was restyled anyway"
        assert doomed in list(viewer.layers)


class TestALazyLoadThatReadsTooMuchAsksFirst:
    """A first press is a Load rather than an Update, and goes through
    `_forced_eager_over_budget`, a gate that only ever fires for eager, so a lazy load
    needs a gate of its own. Measured on the ten-position file, per-layer shape
    (81, 2298, 2732) uint16: 40 layers loaded lazily allocate 2633 MiB at their peak.

    What it is compared against is HALF of free memory, the same fraction the update
    admission uses, because the lazy figure is the looser bound of the two. The eager
    gate compares against all of free memory because Auto has already refused eager
    above half before it can be reached, and lazy has no such band in front of it.
    """

    def _many_positions(self, qtbot, monkeypatch):
        return _panel(
            qtbot,
            monkeypatch,
            axes=("P", "C", "Z", "Y", "X"),
            shape=(8, 2, 3, 16, 16),
            channels=("GFP", "RFP"),
        )

    def test_a_lazy_load_whose_insertion_does_not_fit_asks(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._many_positions(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        for box in widget._position_checkboxes:
            box.setChecked(True)
        _tick(widget, {0, 1})

        # Read once and pinned. Calling resolve_strategy() from inside the stub
        # would ask available_ram_bytes() again and recurse for ever.
        insert = widget.resolve_strategy().insert_bytes
        assert insert > 0, "this file has to cost something to insert for the test to mean anything"
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: insert)

        asked: list = []
        cancel = widget_module.QMessageBox.StandardButton.Cancel
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: asked.append(a[2] if len(a) > 2 else "") or cancel),
        )

        widget._load_into_napari()

        assert asked, "a lazy load read twice the threshold and said nothing"
        assert "reads about" in asked[0], asked
        assert "Tick fewer positions" in asked[0], asked
        assert list(viewer.layers) == [], "Cancel loaded something anyway"

        # And the other answer to the same question.
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: asked.append(a[2] if len(a) > 2 else "") or _OK),
        )
        widget._load_into_napari()

        assert len(viewer.layers) == 16

    def test_channels_alone_can_cross_the_threshold(self, qtbot, monkeypatch) -> None:
        """Free is pinned so that one position of ONE channel is comfortably under the
        threshold and one position of every channel is over it.

        Nothing about the positions changes between the two, so the only thing that can
        move the figure is what each extra layer keeps of a read that both presses share.
        A figure blind to channels does not move at all, and on the real file that admits
        a one-position eight-channel press allocating 597 MiB while stopping a
        two-position press allocating 499 MiB.
        """
        widget, viewer = self._many_positions(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        for index, box in enumerate(widget._position_checkboxes):
            box.setChecked(index == 0)
        _tick(widget, {0})
        one_channel = widget.resolve_strategy().insert_bytes
        _tick(widget, {0, 1})
        every_channel = widget.resolve_strategy().insert_bytes
        assert one_channel < every_channel, "the figure has to move for this to test anything"

        # Between the two, so the same positions are asked about differently.
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 2 * one_channel + 2)
        asked: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: asked.append(a[2] if len(a) > 2 else "") or _OK),
        )

        _tick(widget, {0})
        assert widget._lazy_read_over_budget() is False, "one channel of one position fits"
        _tick(widget, {0, 1})
        assert widget._lazy_read_over_budget() is True, "both channels of the same position do not"

        widget._load_into_napari()

        assert asked, "a press over the threshold said nothing"
        assert "reads about" in asked[0], asked
        assert len(viewer.layers) == 2

    def test_an_ordinary_lazy_load_is_not_asked_about(self, qtbot, monkeypatch) -> None:
        """The gate has to be quiet for every load anybody actually makes."""
        widget, viewer = self._many_positions(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)
        for box in widget._position_checkboxes:
            box.setChecked(True)
        _tick(widget, {0, 1})
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 64 * 1024**3)
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("asked about a lazy load that fits many times over")),
        )

        widget._load_into_napari()

        assert len(viewer.layers) == 16


class TestTheLazyGateSaysSomethingFollowable:
    """A remedy nobody can carry out is not a remedy.

    The sentence names the levers that MOVE THIS FIGURE, read off what is ticked rather
    than off either rule. On a single position there is nothing to untick, on a file
    with no P axis there are no positions at all, and on a one-position multi-channel
    press unticking a channel is exactly what clears the gate.
    """

    def _levers(self, qtbot, monkeypatch, positions, ticked, channels):
        """The sentence, for one combination of ticked positions and channels."""
        widget, _viewer = self._panel_with(qtbot, monkeypatch, positions)
        widget._memory_lazy_radio.setChecked(True)
        if positions is not None:
            for index, box in enumerate(widget._position_checkboxes):
                box.setChecked(index in ticked)
        _tick(widget, channels)
        insert = widget.resolve_strategy().insert_bytes
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: insert)
        said: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: said.append(a[2] if len(a) > 2 else "") or _OK),
        )
        widget._load_into_napari()
        assert said, "the gate has to fire for this test to say anything"
        return said[0]

    @pytest.mark.parametrize(
        ("positions", "ticked", "channels", "present", "absent"),
        [
            # One position, several channels: the channel is the only lever.
            pytest.param(4, {0}, {0, 1}, ["Tick fewer channels to read less."], ["nothing to untick"], id="channels"),
            pytest.param(4, {0, 1, 2, 3}, {0, 1}, ["Tick fewer positions and channels to read less."], [], id="both"),
            pytest.param(4, {0, 1, 2, 3}, {0}, ["Tick fewer positions to read less."], [], id="positions"),
            # One of each, where there is no lever at all.
            pytest.param(
                4,
                {0},
                {0},
                ["one position and one channel", "nothing to untick that would read less"],
                ["Tick fewer"],
                id="one-of-each",
            ),
            # A file with no P axis at all says the same.
            pytest.param(None, set(), {0}, [], ["Tick fewer positions"], id="no-positions"),
        ],
    )
    def test_the_sentence_names_the_levers_that_are_ticked(
        self, qtbot, monkeypatch, positions, ticked, channels, present, absent
    ) -> None:
        """The table of levers, read off what is ticked."""
        text = self._levers(qtbot, monkeypatch, positions, ticked, channels)

        for phrase in present:
            assert phrase in text, text
        for phrase in absent:
            assert phrase not in text, text

    def _panel_with(self, qtbot, monkeypatch, positions):
        if positions is None:
            return _panel(qtbot, monkeypatch, axes=("C", "Z", "Y", "X"), shape=(2, 3, 16, 16), channels=("a", "b"))
        return _panel(
            qtbot,
            monkeypatch,
            axes=("P", "C", "Z", "Y", "X"),
            shape=(positions, 2, 3, 16, 16),
            channels=("a", "b"),
        )

    def _ask(self, qtbot, monkeypatch, positions, ticked):
        widget, _viewer = self._panel_with(qtbot, monkeypatch, positions)
        widget._memory_lazy_radio.setChecked(True)
        if positions is not None:
            for index, box in enumerate(widget._position_checkboxes):
                box.setChecked(index in ticked)
        _tick(widget, {0, 1})
        insert = widget.resolve_strategy().insert_bytes
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: insert)
        said: list = []
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: said.append(a[2] if len(a) > 2 else "") or _OK),
        )
        widget._load_into_napari()
        assert said, "the gate has to fire for this test to say anything"
        return said[0]


class TestOnePressRaisesOneMemoryDialog:
    """Two dialogs about one press quoting two different numbers is worse than one.

    `_forced_eager_over_budget` exempts itself when the lazy failure is already known,
    and the lazy gate does the same.
    """

    def test_the_lazy_gate_stands_down_once_the_lazy_failure_is_known(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(
            qtbot, monkeypatch, axes=("P", "C", "Z", "Y", "X"), shape=(4, 2, 3, 16, 16), channels=("a", "b")
        )
        widget._memory_lazy_radio.setChecked(True)
        for box in widget._position_checkboxes:
            box.setChecked(True)
        _tick(widget, {0, 1})
        insert = widget.resolve_strategy().insert_bytes
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: insert)
        assert widget._lazy_read_over_budget(), "it has to fire before the failure is known"

        widget._lazy_failure = "simulated: this file cannot be opened as a Dask array"

        assert not widget._lazy_read_over_budget(), "it must stand down once the other dialog owns the press"


class TestAHiddenPanelIsRefusedRatherThanAsked:
    """A QWidget cannot exist without a QApplication, so `QApplication.instance() is
    None` is never true from a live widget and guards nothing. A script driving this
    panel then reaches the real `QMessageBox.warning`, which enters a modal event loop
    and never returns.

    Being SHOWN is what separates the two. napari shows a dock it adds and a script does
    not, and a user cannot press a button on a dock they cannot see.
    """

    def _hidden(self, qtbot, monkeypatch, **kwargs):
        widget, viewer = _panel(qtbot, monkeypatch, **kwargs)
        widget.hide()
        assert not widget.isVisible()
        return widget, viewer

    def test_no_one_to_ask_is_true_for_a_hidden_panel_and_false_for_a_shown_one(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)

        assert widget.isVisible(), "the shared panel is shown, as napari shows a dock"
        assert widget._no_one_to_ask() is False
        widget.hide()
        assert widget._no_one_to_ask() is True

    def test_a_lazy_load_over_the_threshold_refuses_instead_of_raising_a_modal(self, qtbot, monkeypatch) -> None:
        """No dialog to put the question on means no load."""
        widget, viewer = self._hidden(
            qtbot, monkeypatch, axes=("P", "C", "Z", "Y", "X"), shape=(4, 2, 3, 16, 16), channels=("a", "b")
        )
        widget._memory_lazy_radio.setChecked(True)
        for box in widget._position_checkboxes:
            box.setChecked(True)
        _tick(widget, {0, 1})
        insert = widget.resolve_strategy().insert_bytes
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: insert)
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("a modal nobody can see was raised at a script")),
        )
        notes: list = []
        widget._notify = notes.append

        widget._load_into_napari()

        assert list(viewer.layers) == []
        assert notes and "Nothing was loaded" in notes[0], notes


class TestEveryModalThisPanelRaisesIsGuarded:
    """All five of the panel's modals, not the two `_no_one_to_ask` was written for.

    These drive the CONDITION rather than the modal, because a test that reaches a real
    modal cannot report back.
    """

    def _hidden(self, qtbot, monkeypatch, **kwargs):
        widget, viewer = _panel(qtbot, monkeypatch, **kwargs)
        widget.hide()
        assert widget._no_one_to_ask(), "the panel has to be unaskable for any of this to mean anything"
        return widget, viewer

    def test_an_eager_load_over_budget_refuses_instead_of_hanging(self, qtbot, monkeypatch) -> None:
        """The eager confirmation, guarded like its siblings."""
        widget, viewer = self._hidden(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        assert widget._forced_eager_over_budget(), "the gate has to fire for this to test anything"
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("a modal nobody can answer was raised at a script")),
        )
        notes: list = []
        widget._notify = notes.append

        widget._load_into_napari()

        assert list(viewer.layers) == []
        assert notes and "Nothing was loaded" in notes[0], notes

    def test_a_lazy_failure_raises_the_documented_exception_instead_of_hanging(self, qtbot, monkeypatch) -> None:
        """LazyUnavailableError is public and documented, so a headless lazy failure raises it."""
        from napari_nd2._core import LazyUnavailableError

        widget, _viewer = self._hidden(qtbot, monkeypatch)
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "warning",
            staticmethod(lambda *a, **k: pytest.fail("a modal nobody can answer was raised at a script")),
        )

        with pytest.raises(LazyUnavailableError) as raised:
            widget._confirm_eager_after_lazy_failure(1 << 20)

        assert "could not be opened as a Dask array" in str(raised.value)

    def test_removing_a_row_with_layers_refuses_instead_of_hanging(self, qtbot, monkeypatch) -> None:
        """The Remove button on every file row."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_button.click()
        assert len(viewer.layers) == 2
        widget.hide()
        monkeypatch.setattr(
            widget_module.QMessageBox,
            "question",
            staticmethod(lambda *a, **k: pytest.fail("a modal nobody can answer was raised at a script")),
        )
        notes: list = []
        widget._notify = notes.append
        entry = widget._entry()

        widget._forget_entry(entry)

        assert len(viewer.layers) == 2, "neither answer to the question was picked for the caller"
        assert notes and "was not removed" in notes[0], notes

    def test_and_a_row_with_no_layers_is_removed_without_asking(self, qtbot, monkeypatch) -> None:
        """The guard must only stand in front of the question, not the removal."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_button.click()
        entry = widget._entry()
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        widget.hide()

        widget._forget_entry(entry)

        assert widget._file_list().entries() == []


class TestWritingIntoOurArrayIsNotSeenAndTheConsequenceIsSilent:
    """The half that is not protected, driven through a real press.

    ``layer.data[...] = 9999`` in the console leaves the layer holding nothing the file
    ever contained, and the object is still the one this plugin put there, so
    ``data_replaced`` says False and the layer is treated as the plugin's own. These
    three say what that costs, beside the control that shows the same two presses being
    refused when the OBJECT was replaced instead.
    """

    def _written_into(self, qtbot, monkeypatch):
        """Two eager layers, one of which the user has overwritten in place."""
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        notes: list[str] = []
        widget._notify = notes.append
        victim = _by_channel(viewer)[1]
        theirs = victim.data
        victim.data[...] = 9999

        assert victim.data is theirs, "the point of this fixture is that the object did not change"
        assert bool((victim.data == 9999).all()), "every pixel is the user's now"
        assert registry.data_replaced(viewer, victim) is False, "an in-place write is not seen"
        return widget, viewer, notes, victim, theirs

    def test_unticking_it_deletes_the_users_pixels_and_says_nothing(self, qtbot, monkeypatch) -> None:
        """The untick that is refused for a replaced array goes through for this one."""
        widget, viewer, notes, victim, theirs = self._written_into(qtbot, monkeypatch)

        _tick(widget, {0})
        plan = widget._current_plan()
        assert plan.remove == ((0, 1),), "the layer is an ordinary removal, not a conflict"
        assert plan.conflict == (), "nothing here reads as somebody else's array"

        widget._update_into_napari()

        assert not any(layer is victim for layer in viewer.layers), "the layer was kept after all"
        assert notes == [], f"the press said something about it: {notes}"
        assert bool((theirs == 9999).all()), "the array object itself is untouched, it is just no longer shown"

    def test_a_resample_writes_over_the_users_pixels_and_says_nothing(self, qtbot, monkeypatch) -> None:
        """The overwrite that is refused for a replaced array goes through for this one."""
        widget, viewer, notes, victim, theirs = self._written_into(qtbot, monkeypatch)

        widget._resample_iso_radio.setChecked(True)
        plan = widget._current_plan()
        assert (0, 1) in plan.replace, "the layer is an ordinary reload, not a conflict"
        assert plan.conflict == () and plan.held_back == (), "nothing was held back for it"

        widget._update_into_napari()

        assert any(layer is victim for layer in viewer.layers), "the layer itself should survive a reload"
        assert victim.data is not theirs, "a resample builds a new array, which is the whole point"
        assert not bool((np.asarray(victim.data) == 9999).all()), "the user's pixels are gone"
        assert notes == [], f"the press said something about it: {notes}"

    def test_the_same_two_presses_are_refused_when_the_OBJECT_was_replaced(self, qtbot, monkeypatch) -> None:
        """The control. One line of the fixture differs and both presses reverse.

        Without this the two tests above read as a description of Update rather
        than as the price of one comparison being identity.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        _tick(widget, {0, 1})
        widget._update_into_napari()
        notes: list[str] = []
        widget._notify = notes.append
        victim = _by_channel(viewer)[1]
        mine = np.full(np.asarray(victim.data).shape, 9999, np.uint16)
        victim.data = mine

        assert registry.data_replaced(viewer, victim) is True, "a replacement is seen"

        _tick(widget, {0})
        assert widget._current_plan().remove == (), "an untick of a replaced array is not a removal"
        assert widget._current_plan().conflict == ((0, 1),)
        widget._update_into_napari()
        assert any(layer is victim for layer in viewer.layers), "the layer was deleted after all"
        assert victim.data is mine, "their array was thrown away"

        _tick(widget, {0, 1})
        widget._resample_iso_radio.setChecked(True)
        plan = widget._current_plan()
        assert plan.replace == (), "a replaced array is never reloaded in place"
        assert plan.conflict == ((0, 1),) and plan.held_back == ((0, 0),), plan.summary()
        widget._update_into_napari()
        assert victim.data is mine, "their array was written over"
