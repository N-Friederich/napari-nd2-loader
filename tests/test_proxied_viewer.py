"""The panel as napari really builds it, which is behind a proxy.

``napari/_qt/qt_main_window.py:1920`` (napari 0.7.0) is the only route a user's
dock widget is ever constructed by::

    kwargs["napari_viewer"] = PublicOnlyProxy(viewer)

Every other test in this suite writes ``ND2ReaderWidget(ViewerModel())``. napari
never does that, and the difference is not cosmetic. ``PublicOnlyProxy`` is a
``wrapt`` object proxy that wraps values coming OUT OF A CALL and leaves ITERATION
alone, so::

    proxy.add_image(...) is viewer.layers[-1]   ->  False
    list(proxy.layers)[0] is viewer.layers[0]   ->  True

This plugin decides ownership by ``is``. Take the layers it makes from a call and
the layers it compares them against from iteration, and in the GUI it owns
nothing it added: every press reads its own layers as absent and adds them again.

The proxy needs no window, no canvas and no OpenGL, so this condition costs
nothing to drive.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from napari.components import ViewerModel
from napari.utils._proxies import PublicOnlyProxy

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _files, _settings
from napari_nd2_loader._files import for_viewer
from napari_nd2_loader._widget import ND2ReaderWidget, _PairAlreadyLoaded
from napari_nd2_loader._registry import METADATA_KEY, registry

from ._fakes import make_nd2_class, patch_nd2_file


@pytest.fixture(autouse=True)
def _clean():
    _settings.reset_for_testing()
    _files.reset_for_testing()
    yield
    _settings.reset_for_testing()
    _files.reset_for_testing()


def _panel(qtbot, monkeypatch, *, proxied: bool = True, positions: int = 3, channels: int = 2):
    """A widget built the way napari builds one, over a real ``ViewerModel``."""
    shape = (positions, channels, 3, 8, 8)
    data = np.arange(math.prod(shape), dtype=np.uint16).reshape(shape)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(
            data,
            ("P", "C", "Z", "Y", "X"),
            voxel=(2.0, 0.5, 0.5),
            channel_names=tuple(f"ch{index}" for index in range(channels)),
        ),
    )
    viewer = ViewerModel()
    widget = ND2ReaderWidget(PublicOnlyProxy(viewer) if proxied else viewer)
    qtbot.addWidget(widget)
    widget.show()
    widget._notify = lambda _message: None
    widget.set_path("sample.nd2")
    widget._memory_eager_radio.setChecked(True)
    return widget, viewer


def _tick(boxes, wanted) -> None:
    for index, box in enumerate(boxes):
        box.setChecked(index in wanted)


def _pairs(viewer) -> list[tuple[int, int]]:
    """Every (position, channel) in the viewer, duplicates included.

    Deliberately NOT ``FileEntry.loaded_pairs``, which collapses duplicates with
    ``setdefault`` and so cannot see a pair held by two layers.
    """
    found = []
    for layer in viewer.layers:
        record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
        if isinstance(record, dict):
            found.append((int(record["position_index"]), int(record["channel_index"])))
    return found


class TestTheProxyItself:
    """The wrapper comes off once, in ``__init__``, and a bare viewer is left as it is."""

    @pytest.mark.parametrize("proxied", [True, False], ids=["behind the proxy", "bare"])
    def test_the_widget_holds_the_viewer_and_not_the_wrapper(self, qtbot, monkeypatch, proxied) -> None:
        widget, viewer = _panel(qtbot, monkeypatch, proxied=proxied)
        assert widget.viewer is viewer


class TestEveryLayerThePanelAddsIsOneItOwns:
    """A layer the panel adds and does not own is one the next press adds again."""

    def test_a_load_owns_what_it_loaded(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        assert len(viewer.layers) == 2
        assert [layer for layer in viewer.layers if not registry.owns(viewer, layer)] == []

    def test_an_update_owns_what_it_added(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        _tick(widget._position_checkboxes, {0, 2})
        widget._update_button.click()

        assert len(viewer.layers) == 4
        assert [layer for layer in viewer.layers if not registry.owns(viewer, layer)] == []
        assert [registry.recipe_of(viewer, layer) for layer in viewer.layers].count(None) == 0

    def test_a_second_identical_press_adds_nothing(self, qtbot, monkeypatch) -> None:
        """The smallest form of it: no user action at all between the two presses."""
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        before = [id(layer) for layer in viewer.layers]
        widget._update_button.click()
        widget._update_button.click()

        assert [id(layer) for layer in viewer.layers] == before
        assert sorted(_pairs(viewer)) == [(0, 0), (0, 1)]


class TestTwoLongSequencesThroughTheRealButton:
    """Driven through the real button, in one widget, with no fresh fixture."""

    def test_untick_retick_delete_by_hand_then_add_a_position(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()
        kept = next(
            layer for layer in viewer.layers if _pairs(viewer) and layer.metadata[METADATA_KEY]["channel_index"] == 0
        )

        _tick(widget._channel_checkboxes, {0})
        widget._update_button.click()
        assert sorted(_pairs(viewer)) == [(0, 0)]

        _tick(widget._channel_checkboxes, {0, 1})
        widget._update_button.click()
        assert sorted(_pairs(viewer)) == [(0, 0), (0, 1)]
        assert kept in list(viewer.layers)

        doomed = next(layer for layer in viewer.layers if layer.metadata[METADATA_KEY]["channel_index"] == 1)
        viewer.layers.selection.clear()
        viewer.layers.selection.add(doomed)
        viewer.layers.remove_selected()
        assert sorted(_pairs(viewer)) == [(0, 0)]

        _tick(widget._position_checkboxes, {0, 2})
        widget._update_button.click()

        assert sorted(_pairs(viewer)) == [(0, 0), (0, 1), (2, 0), (2, 1)]
        assert len(_pairs(viewer)) == len(set(_pairs(viewer)))
        assert kept in list(viewer.layers)

    def test_unticking_a_position_removes_it_and_inserts_nothing(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        _tick(widget._position_checkboxes, {0, 2})
        widget._update_button.click()
        p2 = {id(layer) for layer in viewer.layers if layer.metadata[METADATA_KEY]["position_index"] == 2}
        assert len(p2) == 2

        _tick(widget._position_checkboxes, {2})
        widget._update_button.click()

        assert sorted(_pairs(viewer)) == [(2, 0), (2, 1)]
        assert {id(layer) for layer in viewer.layers} == p2


class TestADuplicateIsRefusedRatherThanMade:
    def test_inserting_a_pair_that_is_already_loaded_raises_and_names_it(self, qtbot, monkeypatch) -> None:
        """The last-moment check, driven by asking for a pair that is already there.

        Reached here by calling the insert directly, which is the only way to put
        the panel in the state the check exists for: through the button it is
        unreachable, and that is the point of it.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()
        entry = widget._entry()
        before = [id(layer) for layer in viewer.layers]

        prepared = widget._prepare_selection(pairs=((0, 1),), already_confirmed=True)
        assert prepared is not None
        planned, mode = prepared
        with pytest.raises(_PairAlreadyLoaded) as raised:
            widget._insert_layer(entry, planned[0], entry.load_id, mode)

        assert "position 0, channel 1" in str(raised.value)
        assert raised.value.pair == (0, 1)
        assert [id(layer) for layer in viewer.layers] == before


class TestWhatThePreviewSaysAboutAManualDeletion:
    def test_it_names_a_layer_deleted_outside_the_plugin(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        doomed = next(layer for layer in viewer.layers if layer.metadata[METADATA_KEY]["channel_index"] == 1)
        viewer.layers.selection.clear()
        viewer.layers.selection.add(doomed)
        viewer.layers.remove_selected()

        text = widget._update_preview_label.text()
        assert "deleted outside it" in text
        assert widget._update_button.isEnabled()
        # The box stays ticked. A channel's box means the channel is desired, and
        # somebody deleting one of its layers is not a change of mind.
        assert widget._channel_checkboxes[1].isChecked()


def _adopt_a_twin(viewer, entry) -> None:
    """A second layer for (0,0), adopted into the same group.

    No user route reaches this, which is the point: the check exists to say so if
    one ever does.
    """
    original = next(layer for layer in viewer.layers if layer.metadata[METADATA_KEY]["channel_index"] == 0)
    twin = viewer.add_image(np.zeros_like(original.data), name="a twin")
    twin.metadata = dict(original.metadata)
    registry.adopt(viewer, entry.load_id, [twin])


def _wipe_the_record(viewer, _entry) -> None:
    """A layer of the group that no longer says which pair it holds."""
    viewer.layers[0].metadata = {}


class TestTheBijectionCheckSpeaks:
    """The check has to speak, so turning the whole function into a no-op has to fail here.

    A check nothing ever asks anything is the same as no check at all.
    """

    def _said(self, widget) -> list[str]:
        said: list[str] = []
        widget._notify = said.append
        return said

    @pytest.mark.parametrize(
        ("corrupt", "phrases"),
        [
            pytest.param(
                _adopt_a_twin,
                ("position 0, channel 0 is held by 2 layers", "'a twin'"),
                id="a pair held by two layers",
            ),
            pytest.param(
                _wipe_the_record,
                ("has lost its description", "left as it is", "Delete it from the layer list"),
                id="a layer with no record",
            ),
        ],
    )
    def test_it_names_a_pair_two_layers_of_one_group_hold(self, qtbot, monkeypatch, corrupt, phrases) -> None:
        """One row per trouble the check can find: a pair held twice, a layer with no record."""
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()
        entry = widget._entry()
        corrupt(viewer, entry)

        said = self._said(widget)
        widget._check_group_bijection(entry, "updating")

        assert said, "the check said nothing about a group that does not describe itself"
        for phrase in phrases:
            assert phrase in said[0]

    def test_it_says_nothing_about_a_sound_group(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0, 2})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        said = self._said(widget)
        widget._check_group_bijection(widget._entry(), "loading")

        assert said == []

    def test_two_rows_for_one_path_each_holding_the_same_pair_are_not_a_defect(self, qtbot, monkeypatch) -> None:
        """Opening a file twice produces two sets of layers, which is right.

        Each group holds (0, 0), so the check stays silent. A viewer-wide version
        of the rule would report a second open as trouble.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0})
        widget._load_into_napari()
        said = self._said(widget)
        widget._load_into_napari()

        assert len(viewer.layers) == 2
        assert _pairs(viewer) == [(0, 0), (0, 0)]
        rows = for_viewer(viewer).entries()
        assert len(rows) == 2
        assert rows[0].load_id != rows[1].load_id
        assert [message for message in said if "does not describe its layers" in message] == []

    def test_a_failure_inside_it_cannot_fail_the_press(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0})
        widget._load_into_napari()
        entry = widget._entry()
        monkeypatch.setattr(
            type(entry), "layers", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")), raising=False
        )

        widget._check_group_bijection(entry, "updating")  # must not raise


class TestThePanelKeepsAnsweringAfterATailThatRaises:
    """`_batching` must not latch True for the life of the dock."""

    def test_an_exception_in_the_tail_does_not_latch_batching(self, qtbot, monkeypatch) -> None:
        """The contract, stated as a property of the region rather than of one call.

        The real route needs no injection: ``layer.data.resize(refcheck=False)``
        in napari's console, which ``registry.data_replaced`` says in its own
        docstring it cannot see, leaves the layer describable by nothing, so it
        is not held back as a conflict and the transform branch reaches
        ``layer.scale = ...``, which raises IndexError. Here the raise is
        injected at the last statement of the same branch, because that resize
        needs an array nothing else has a view of and what is pinned is the
        region rather than the one way into it.

        Latched, ``_refresh_update_button`` returns at its first line for the life
        of the dock and the preview stops answering the tick boxes.
        """
        widget, _viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        def explode(*_args, **_kwargs):
            raise IndexError("too many indices for array: array is 1-dimensional, but 3 were indexed")

        monkeypatch.setattr(widget, "_sync_layer_units", explode)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        assert widget._batching is False
        before = widget._update_preview_label.text()
        _tick(widget._position_checkboxes, {0, 2})
        assert widget._update_preview_label.text() != before, "the preview stopped answering the tick boxes"


class TestTheRecordOfAHandDeletionSurvivesAPress:
    """`applied_pairs` is accumulated rather than recomputed, so a press does not erase it."""

    def test_a_press_that_does_not_restore_it_still_remembers_it(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0, 2})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        doomed = next(
            layer
            for layer in viewer.layers
            if (layer.metadata[METADATA_KEY]["position_index"], layer.metadata[METADATA_KEY]["channel_index"]) == (2, 1)
        )
        viewer.layers.selection.clear()
        viewer.layers.selection.add(doomed)
        viewer.layers.remove_selected()
        assert "deleted outside it" in widget._update_preview_label.text()

        # A press that does other work and does NOT restore (2,1): untick channel
        # 1 entirely, so the pair is not even asked for.
        _tick(widget._channel_checkboxes, {0})
        widget._update_button.click()
        assert sorted(_pairs(viewer)) == [(0, 0), (2, 0)]

        # Ask for it again. It is still a layer this plugin built and lost.
        _tick(widget._channel_checkboxes, {0, 1})
        text = widget._update_preview_label.text()
        assert "2 to add" in text
        assert "1 of them is a layer this plugin loaded and that was deleted outside it" in text

    def test_the_plugins_own_removal_leaves_the_pair_out(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0, 2})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        _tick(widget._position_checkboxes, {0})
        widget._update_button.click()
        _tick(widget._position_checkboxes, {0, 2})

        text = widget._update_preview_label.text()
        assert "2 to add" in text
        assert "deleted outside it" not in text

    def test_a_press_that_removed_them_and_then_raised_makes_no_false_claim(self, qtbot, monkeypatch) -> None:
        """The other half of the same rule.

        The removal loop runs before the transform branch, so a press that
        removes pairs and then raises has already filled `dropped`. A write
        sitting after the transform never runs, the removed pairs stay in
        `applied_pairs`, and re-ticking them reads as somebody else's deletion.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0, 2})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._load_into_napari()

        def explode(*_args, **_kwargs):
            raise IndexError("too many indices for array: array is 1-dimensional, but 3 were indexed")

        monkeypatch.setattr(widget, "_sync_layer_units", explode)
        _tick(widget._position_checkboxes, {0})
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        assert sorted(_pairs(viewer)) == [(0, 0), (0, 1)], "the press did not remove P2"
        assert sorted(widget._entry().applied_pairs) == [(0, 0), (0, 1)]

        widget._units_pixels_radio.setChecked(True)
        _tick(widget._position_checkboxes, {0, 2})
        text = widget._update_preview_label.text()
        assert "2 to add" in text
        assert "deleted outside it" not in text


class TestTheRestOfThePanelUnderTheProxy:
    """The rest of the surface, under the condition napari really builds a widget in.

    ``_unproxied`` runs ONCE, in ``__init__``, so everything the panel reaches
    through ``self.viewer`` is the real object by construction. What the tests
    above do not drive is the other half of the panel: a row switch, a reload
    that writes into a layer in place, a rollback that takes layers back by
    identity, the units buttons resolving their group off ``selection.active``,
    and the reader's own ticket sealing into the same viewer a proxied panel is
    watching.
    """

    def test_a_row_switch_resolves_the_right_group(self, qtbot, monkeypatch) -> None:
        """Two files in one viewer, and the panel showing the one it was asked for."""
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._update_button.click()
        first = widget._entry()

        widget.set_path("other.nd2")
        _tick(widget._position_checkboxes, {1})
        _tick(widget._channel_checkboxes, {0})
        widget._update_button.click()
        second = widget._entry()
        assert first is not second

        widget._show_entry(first)
        assert widget._entry() is first
        assert sorted(first.loaded_pairs(viewer)) == [(0, 0), (0, 1)]
        assert sorted(second.loaded_pairs(viewer)) == [(1, 0)]
        assert all(registry.owns(viewer, layer) for layer in viewer.layers)

    def test_a_reload_writes_into_the_layer_it_already_owns(self, qtbot, monkeypatch) -> None:
        """The replace phase: the object stays, only what it holds changes.

        ``registry.note_data`` is keyed on the layer by identity, so a proxy here
        would record the new array against an object the viewer does not hold and
        the next press would read the layer as taken over.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._update_button.click()
        before = [id(layer) for layer in viewer.layers]

        widget._memory_lazy_radio.setChecked(True)
        assert set(widget._current_plan().replace) == {(0, 0), (0, 1)}, "this has to be a reload"
        widget._update_button.click()

        assert [id(layer) for layer in viewer.layers] == before, "the layer objects survived"
        assert all(registry.owns(viewer, layer) for layer in viewer.layers)
        assert not any(registry.data_replaced(viewer, layer) for layer in viewer.layers), (
            "the plugin's own swap must not read as somebody taking the layer over"
        )
        assert sorted(_pairs(viewer)) == [(0, 0), (0, 1)], "one layer per pair, still"

    def test_a_failed_update_takes_back_exactly_what_it_added(self, qtbot, monkeypatch) -> None:
        """``_roll_back`` removes by identity, and the registry forgets by identity."""
        widget, viewer = _panel(qtbot, monkeypatch, channels=3)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0})
        widget._update_button.click()
        survivor = viewer.layers[0]

        real_insert = widget._insert_layer
        calls: list = []

        def one_then_fail(*args, **kwargs):
            if calls:
                raise RuntimeError("the second insert of this press")
            calls.append(1)
            return real_insert(*args, **kwargs)

        widget._insert_layer = one_then_fail
        _tick(widget._channel_checkboxes, {0, 1, 2})
        widget._update_button.click()

        assert list(viewer.layers) == [survivor], "the viewer is as it was"
        assert registry.owns(viewer, survivor)
        assert sorted(widget._entry().loaded_pairs(viewer)) == [(0, 0)]

    def test_the_units_buttons_resolve_their_group_off_the_selection(self, qtbot, monkeypatch) -> None:
        """``selection.active`` comes back WRAPPED through a proxy.

        ``registry.load_id_of`` compares it by ``is``, so an active layer that
        arrived wrapped resolves to no group and the button retargets itself at
        "the most recent group" instead of the one the user is looking at.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._update_button.click()
        first = widget._entry().load_id

        widget.set_path("other.nd2")
        _tick(widget._position_checkboxes, {1})
        _tick(widget._channel_checkboxes, {0})
        widget._update_button.click()

        wanted = registry.layers_of(viewer, first)[0]
        viewer.layers.selection.clear()
        viewer.layers.selection.add(wanted)
        viewer.layers.selection.active = wanted

        group = widget._resolve_load_group()
        assert group.status == "ok"
        assert [id(layer) for layer in group.layers] == [id(layer) for layer in registry.layers_of(viewer, first)], (
            "the group under the cursor, not the newest one"
        )

    def test_the_readers_own_ticket_seals_into_the_same_viewer(self, qtbot, monkeypatch) -> None:
        """The other door, in a viewer a proxied panel is watching.

        The reader takes its viewer from ``napari.current_viewer()`` rather than
        from the widget, and the ticket claims ``event.value``. Both are the real
        object, so the two doors key the same registry group and the panel owns
        what the reader registered.
        """
        from napari_nd2_loader._files import for_viewer
        from napari_nd2_loader._registry import tickets

        _widget, viewer = _panel(qtbot, monkeypatch)
        load_id = "sealed-by-the-reader"
        snapshot = {
            "path": "dropped.nd2",
            "sizes": {"C": 2, "Z": 3, "Y": 8, "X": 8},
            "dtype": "uint16",
            "axes": ["C", "Z", "Y", "X"],
            "voxel_um": {"Z": 2.0, "Y": 0.5, "X": 0.5},
            "channel_names": ["ch0", "ch1"],
            "position_names": [],
            "loaded_channels": [0, 1],
        }
        arrays = [np.zeros((3, 8, 8), np.uint16) for _ in range(2)]
        tickets.open(viewer, load_id, snapshot["path"], snapshot, list(arrays))
        for index, array in enumerate(arrays):
            layer = viewer.add_image(
                array,
                name=f"dropped_ch{index}",
                metadata={
                    METADATA_KEY: {
                        "load_id": load_id,
                        "position_index": 0,
                        "channel_index": index,
                        "source_path": snapshot["path"],
                    }
                },
            )
            tickets.offer(viewer, layer)

        assert all(registry.owns(viewer, layer) for layer in viewer.layers), (
            "the panel owns what the reader's ticket registered"
        )
        assert registry.layers_of(viewer, load_id) == list(viewer.layers)
        entry = next(e for e in for_viewer(viewer) if e.load_id == load_id)
        assert sorted(entry.loaded_pairs(viewer)) == [(0, 0), (0, 1)]
        assert entry.applied_pairs == frozenset({(0, 0), (0, 1)}), "note_read sealed the row"

    def test_removing_a_file_row_takes_its_own_layers_and_no_others(self, qtbot, monkeypatch) -> None:
        """``_forget_entry`` resolves the row's layers by identity before deleting.

        The one place on the panel where a Yes really does destroy layers, so the
        list it resolves has to be this row's and nobody else's.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._update_button.click()
        doomed = widget._entry()

        widget.set_path("other.nd2")
        _tick(widget._position_checkboxes, {1})
        _tick(widget._channel_checkboxes, {0})
        widget._update_button.click()
        keeping = [id(layer) for layer in widget._entry().layers(viewer)]
        going = [id(layer) for layer in doomed.layers(widget.viewer)]
        assert len(going) == 2, "the row being removed has to have layers for this to mean anything"
        foreign = viewer.add_labels(np.zeros((3, 8, 8), np.uint8), name="somebody else's")

        yes = widget_module.QMessageBox.StandardButton.Yes
        monkeypatch.setattr(widget_module.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
        widget._no_one_to_ask = lambda: False
        widget._forget_entry(doomed)

        left = [id(layer) for layer in viewer.layers]
        assert not any(gone in left for gone in going), "the row's own layers went"
        assert id(foreign) in left, "a layer this plugin never loaded is not the row's to delete"
        assert all(kept in left for kept in keeping), "the other row's layers stayed"
        assert not registry.layers_of(viewer, doomed.load_id)

    def test_a_failed_load_rolls_back_and_the_registry_forgets_the_group(self, qtbot, monkeypatch) -> None:
        """The Load door's own rollback, which forgets the group by load id."""
        widget, viewer = _panel(qtbot, monkeypatch, channels=3)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1, 2})

        real_stamp = widget._stamp_layer
        calls: list = []

        def one_then_fail(*args, **kwargs):
            if len(calls) >= 1:
                raise RuntimeError("the second layer of this load")
            calls.append(1)
            return real_stamp(*args, **kwargs)

        widget._stamp_layer = one_then_fail
        widget._load_into_napari()

        assert list(viewer.layers) == [], "nothing of a failed load is left behind"
        assert registry.our_layers(viewer) == []

    def test_a_reload_that_raises_puts_the_old_arrays_back(self, qtbot, monkeypatch) -> None:
        """The swap rollback: the array goes back AND the registry is told it did.

        ``note_data`` is what stops the restored array reading as somebody else's
        on the next press, and it is keyed on the layer by identity.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _tick(widget._position_checkboxes, {0})
        _tick(widget._channel_checkboxes, {0, 1})
        widget._update_button.click()
        layers = list(viewer.layers)
        before = [layer.data for layer in layers]

        real_stamp = widget._stamp_layer
        calls: list = []

        def one_then_fail(*args, **kwargs):
            if calls:
                raise RuntimeError("the second swap of this press")
            calls.append(1)
            return real_stamp(*args, **kwargs)

        widget._stamp_layer = one_then_fail
        widget._memory_lazy_radio.setChecked(True)
        assert set(widget._current_plan().replace) == {(0, 0), (0, 1)}
        widget._update_button.click()

        assert list(viewer.layers) == layers, "the layer objects are the same objects"
        assert [layer.data for layer in viewer.layers] == before, "and hold the arrays they held"
        assert not any(registry.data_replaced(viewer, layer) for layer in viewer.layers), (
            "putting an array back must not read as somebody taking the layer over"
        )

    def test_a_seal_turns_its_own_layers_over_around_a_foreign_one(self, qtbot, monkeypatch) -> None:
        """``reverse_in_place``'s non-contiguous branch, which is identity all through.

        ``_our_indices`` compares ``candidate is layer``, so a proxy in either
        list finds nothing and the reader's layers stay upside down. A foreign
        layer between ours is what takes the branch that moves them one pair at a
        time rather than in one call.
        """
        from napari_nd2_loader._files import user_rows, for_viewer
        from napari_nd2_loader._registry import tickets

        _, viewer = _panel(qtbot, monkeypatch)
        load_id = "sealed-around-a-stranger"
        snapshot = {
            "path": "dropped.nd2",
            "sizes": {"C": 4, "Z": 3, "Y": 8, "X": 8},
            "dtype": "uint16",
            "axes": ["C", "Z", "Y", "X"],
            "voxel_um": {"Z": 2.0, "Y": 0.5, "X": 0.5},
            "channel_names": ["ch0", "ch1", "ch2", "ch3"],
            "position_names": [],
            "loaded_channels": [0, 1, 2, 3],
        }
        arrays = [np.zeros((3, 8, 8), np.uint16) for _ in range(4)]
        tickets.open(viewer, load_id, snapshot["path"], snapshot, list(arrays))
        for index, array in enumerate(arrays):
            layer = viewer.add_image(
                array,
                name=f"dropped_ch{index}",
                metadata={
                    METADATA_KEY: {
                        "load_id": load_id,
                        "position_index": 0,
                        "channel_index": index,
                        "source_path": snapshot["path"],
                    }
                },
            )
            if index == 2:
                # Four of ours with a stranger third from the end is the shape that
                # leaves an ADJACENT pair inside a non-contiguous run, which is the
                # one branch of the transposition a three-layer drop never takes.
                viewer.add_labels(np.zeros((3, 8, 8), np.uint8), name="somebody else's")
            tickets.offer(viewer, layer)

        rows = [layer.name for layer in user_rows(viewer)]
        ours = [name for name in rows if name.startswith("dropped_")]
        assert ours == ["dropped_ch0", "dropped_ch1", "dropped_ch2", "dropped_ch3"], rows
        raw = [layer.name for layer in viewer.layers]
        assert raw.index("somebody else's") == 3, ("the stranger kept its own index", raw)
        assert sorted(next(e for e in for_viewer(viewer) if e.load_id == load_id).loaded_pairs(viewer)) == [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
        ]
