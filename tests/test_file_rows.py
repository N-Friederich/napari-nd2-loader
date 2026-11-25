"""The list of open files under the path field.

One row per open ND2, however it arrived. Clicking a row changes what the panel
is describing and nothing else at all, which is the part worth testing: it must
not read the file, must not touch a layer, and must not let a control fire on
its way past.

The list belongs to the viewer and not to the widget, so a dock closed and
reopened finds the same files.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from qtpy.QtWidgets import QLabel, QMessageBox, QPushButton
from napari.components import ViewerModel

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _files, _settings
from napari_nd2_loader._files import for_viewer
from napari_nd2_loader._widget import ND2ReaderWidget
from napari_nd2_loader._registry import METADATA_KEY, registry

from ._fakes import make_nd2_class, patch_nd2_file


@pytest.fixture(autouse=True)
def _clean():
    _settings.reset_for_testing()
    _files.reset_for_testing()
    yield
    _settings.reset_for_testing()
    _files.reset_for_testing()


def _made(shape=(2, 3, 8, 8), axes=("C", "Z", "Y", "X"), names=("GFP", "RFP"), opens=None, reads=None):
    """A stand-in ND2 that counts opens, and whose lazy blocks count reads."""
    data = np.arange(math.prod(shape), dtype=np.uint16).reshape(shape)
    base = make_nd2_class(data, axes, voxel=(2.0, 0.5, 0.5), channel_names=names)

    class Counting(base):
        def __init__(self, path):
            if opens is not None:
                opens.append(path)
            super().__init__(path)

        def to_dask(self, wrapper: bool = True, copy: bool = True):
            array = super().to_dask(wrapper=wrapper, copy=copy)
            if reads is None:
                return array
            return array.map_blocks(lambda block: (reads.append(1), block)[1], dtype=array.dtype)

    return Counting


def _panel(qtbot, monkeypatch, viewer=None, **kw):
    patch_nd2_file(monkeypatch, widget_module, _made(**kw))
    viewer = viewer if viewer is not None else ViewerModel()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    # Shown, because napari shows a dock it adds and every modal this panel
    # raises is refused rather than asked when nobody can see it.
    widget.show()
    widget._notify = lambda _message: None
    return widget, viewer


def _rows(widget) -> list:
    layout = widget._file_rows_layout
    return [layout.itemAt(i).widget() for i in range(layout.count())]


def _row_text(row) -> tuple[str, str]:
    buttons = row.findChildren(QPushButton)
    label = row.findChildren(QLabel)[0]
    return buttons[0].text(), label.text()


def _open(widget, path) -> None:
    widget.set_path(path)
    widget._update_into_napari()


class TestOneRowPerOpenFile:
    def test_two_files_are_two_rows_in_the_order_they_were_opened(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)

        _open(widget, "one.nd2")
        _open(widget, "two.nd2")

        assert [_row_text(row)[0] for row in _rows(widget)] == ["one.nd2", "two.nd2"]

    def test_the_same_file_twice_is_still_one_row(self, qtbot, monkeypatch) -> None:
        widget, _viewer = _panel(qtbot, monkeypatch)

        _open(widget, "one.nd2")
        widget.set_path("one.nd2")

        assert len(_rows(widget)) == 1

    def test_a_row_says_whether_its_layers_are_there(self, qtbot, monkeypatch) -> None:
        """And an entry whose layers went keeps its selection, which Update reloads.

        Dropping the entry instead would lose the thing the list is for.
        """
        widget, viewer = _panel(qtbot, monkeypatch)
        _open(widget, "one.nd2")
        assert _row_text(_rows(widget)[0])[1] == "loaded"
        widget._channel_checkboxes[1].setChecked(False)
        widget._update_into_napari()

        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        widget._rebuild_file_rows()

        assert len(_rows(widget)) == 1
        assert _row_text(_rows(widget)[0])[1] == "not loaded"
        assert for_viewer(viewer).current.selection.channels == (0,)

        widget._update_into_napari()

        assert len(viewer.layers) == 1, "loaded again, with the selection the entry kept"
        assert _row_text(_rows(widget)[0])[1] == "loaded"

    def test_the_rows_survive_a_dock_close_and_reopen(self, qtbot, monkeypatch) -> None:
        """They belong to the viewer, which outlives the dock."""
        widget, viewer = _panel(qtbot, monkeypatch)
        _open(widget, "one.nd2")
        _open(widget, "two.nd2")
        widget.close()

        again, _same = _panel(qtbot, monkeypatch, viewer=viewer)

        assert [_row_text(row)[0] for row in _rows(again)] == ["one.nd2", "two.nd2"]


class TestClickingARowChangesNothingElse:
    def _two_open(self, qtbot, monkeypatch, opens, reads):
        widget, viewer = _panel(qtbot, monkeypatch, opens=opens, reads=reads)
        widget._memory_lazy_radio.setChecked(True)
        _open(widget, "one.nd2")
        _open(widget, "two.nd2")
        return widget, viewer

    def test_it_shows_the_other_file(self, qtbot, monkeypatch) -> None:
        """With the selection that file had, put back on the controls."""
        widget, viewer = self._two_open(qtbot, monkeypatch, [], [])
        first = for_viewer(viewer).entries()[0]
        first.selection = first.selection.__class__(positions=(0,), channels=(1,), memory="eager")

        widget._show_entry(first)

        assert widget._path.endswith("one.nd2")
        assert widget._file_edit.text().endswith("one.nd2")
        assert [box.isChecked() for box in widget._channel_checkboxes] == [False, True]
        assert widget._memory_eager_radio.isChecked()

    def test_it_opens_no_file_and_reads_no_block(self, qtbot, monkeypatch) -> None:
        """Nor does it touch a layer or the registry. The click is inert."""
        opens: list = []
        reads: list = []
        widget, viewer = self._two_open(qtbot, monkeypatch, opens, reads)
        opens.clear()
        reads.clear()
        events: list = []
        for name in ("inserted", "removed", "moved", "reordered", "changed"):
            getattr(viewer.layers.events, name).connect(lambda _e, _n=name: events.append(_n))
        layers_before = list(viewer.layers)
        load_ids_before = {id(layer): registry.load_id_of(viewer, layer) for layer in viewer.layers}
        groups_before = registry.groups(viewer)
        assert len(groups_before) == 2, "two files, two groups, or this proves nothing"

        widget._show_entry(for_viewer(viewer).entries()[0])

        assert opens == [], "switching files opened a file"
        assert reads == [], "switching files read a block"
        assert events == [], events
        assert list(viewer.layers) == layers_before
        assert {id(layer): registry.load_id_of(viewer, layer) for layer in viewer.layers} == load_ids_before
        assert registry.groups(viewer) == groups_before

    def test_the_flag_stops_it_even_with_no_blocker_on_the_radio(self, qtbot, monkeypatch) -> None:
        """Two things guard hydration, and toggling a row's radio never mutates the session default.

        The signal blockers stop a toggle reaching the slot at all, and the
        hydrating flag stops ``_on_units_radio_toggled`` recalculating labels
        mid-hydration if one gets through. Toggling a file's radio updates only
        that file row and leaves ``_settings.use_physical_scale`` untouched.
        """
        widget, viewer = self._two_open(qtbot, monkeypatch, [], [])
        assert widget._settings.use_physical_scale is False
        recalc_during_hydration: list[bool] = []
        recalc_after: list[bool] = []
        real_update = widget._update_result_shape_labels

        def spy_update():
            if widget._hydrating:
                recalc_during_hydration.append(True)
            else:
                recalc_after.append(True)
            return real_update()

        monkeypatch.setattr(widget, "_update_result_shape_labels", spy_update)
        # The blockers are taken off the units radios, so only the flag is left.
        every = widget._every_control
        monkeypatch.setattr(
            widget,
            "_every_control",
            lambda: [c for c in every() if c not in (widget._units_pixels_radio, widget._units_physical_radio)],
        )
        real_apply = widget._apply_selection
        radio_calls_during_apply: list[bool] = []

        def spy_apply(selection):
            recalc_during_hydration.clear()
            widget._units_physical_radio.setChecked(True)
            radio_calls_during_apply.extend(recalc_during_hydration)
            return real_apply(selection)

        monkeypatch.setattr(widget, "_apply_selection", spy_apply)

        widget._show_entry(for_viewer(viewer).entries()[0])

        assert radio_calls_during_apply == [], (
            "hydrating flag must stop _on_units_radio_toggled calling _update_result_shape_labels"
        )
        assert widget._settings.use_physical_scale is False, "hydration never rewrites the session default"

        # Positive control: toggling the radio once hydration ends refreshes labels
        # for this file row only, without mutating the viewer's session default.
        recalc_after.clear()
        widget._units_physical_radio.setChecked(True)
        assert recalc_after, "toggling after hydration updates the file's labels"
        assert widget._settings.use_physical_scale is False, "per-file radio never mutates the session default"

    def test_the_blockers_stop_the_handlers_that_do_not_check_the_flag(self, qtbot, monkeypatch) -> None:
        """Restoring a row's units radio under blockers keeps the session default untouched."""
        widget, viewer = self._two_open(qtbot, monkeypatch, [], [])
        assert widget._settings.use_physical_scale is False, "the state this starts from"
        first = for_viewer(viewer).entries()[0]
        first.selection = first.selection.__class__(positions=(0,), channels=(0, 1), units="physical")

        widget._show_entry(first)

        assert widget._settings.use_physical_scale is False, "showing a file rewrote the viewer's units setting"
        assert widget._units_physical_radio.isChecked(), "and it still shows what that file was set to"


class TestTheXButton:
    def _one_open(self, qtbot, monkeypatch):
        widget, viewer = _panel(qtbot, monkeypatch)
        _open(widget, "one.nd2")
        return widget, viewer

    @pytest.mark.parametrize(
        ("answer", "layers_stay", "rows"),
        [("Yes", False, 0), ("No", True, 0), ("Cancel", True, 1)],
        ids=["Yes", "No", "Cancel"],
    )
    def test_yes_takes_the_layers_with_it(self, qtbot, monkeypatch, answer, layers_stay, rows) -> None:
        """One dialog, three answers: Yes takes the layers, No leaves them and
        drops the row, Cancel changes nothing at all."""
        widget, viewer = self._one_open(qtbot, monkeypatch)
        before = list(viewer.layers)
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: getattr(QMessageBox.StandardButton, answer))

        widget._forget_entry(for_viewer(viewer).entries()[0])

        assert list(viewer.layers) == (before if layers_stay else [])
        assert len(_rows(widget)) == rows

    def test_an_entry_with_no_layers_is_not_asked_about(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._one_open(qtbot, monkeypatch)
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        asked: list = []
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(True))

        widget._forget_entry(for_viewer(viewer).entries()[0])

        assert asked == [], "there was nothing to ask about"
        assert _rows(widget) == []

    def test_removing_the_shown_file_shows_another(self, qtbot, monkeypatch) -> None:
        widget, viewer = _panel(qtbot, monkeypatch)
        _open(widget, "one.nd2")
        _open(widget, "two.nd2")
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)

        widget._forget_entry(for_viewer(viewer).entries()[1])

        assert widget._path.endswith("one.nd2")
        assert [_row_text(row)[0] for row in _rows(widget)] == ["one.nd2"]


def test_a_dropped_file_reaches_the_list(qtbot, monkeypatch) -> None:
    """Recording a load in the list is not allowed to fail a read, so the seal path
    catches and logs, and anything that goes wrong in it is invisible. napari's
    ``layer.scale`` is a numpy array, so ``layer.scale or ()`` raises on the
    ambiguous truth value and every dropped file silently fails to make a row.

    A drop is a load like any other, and the list has to know about it whether
    or not the reader stamped the layer: the row comes from the registry, never
    from a layer record.
    """
    from napari_nd2_loader._files import for_viewer
    from napari_nd2_loader._registry import tickets, registry

    viewer = ViewerModel()
    widget, _same = _panel(qtbot, monkeypatch, viewer=viewer)
    data = [np.zeros((4, 6), np.uint16)]
    snapshot = {"path": "/data/dropped.nd2", "sizes": {"C": 2}, "loaded_channels": [0], "strategy": "lazy"}
    tickets.open(viewer, "dropped", "/data/dropped.nd2", snapshot, data)
    layer = viewer.add_image(data[0], metadata={METADATA_KEY: {"position_index": 0, "channel_index": 0}})

    tickets.offer(viewer, layer)

    assert [entry.name for entry in for_viewer(viewer)] == ["dropped.nd2"], "the seal never reached the list"
    recipe = registry.recipe_of(viewer, layer)
    assert recipe is not None, "and it never recorded what was built"
    assert recipe.scale == (1.0, 1.0)
    assert recipe.shape == (4, 6)

    # The same path with no metadata on the layer at all, read off the widget.
    bare = [np.zeros((4, 6), np.uint16)]
    tickets.open(viewer, "bare", "/data/bare.nd2", {"path": "/data/bare.nd2", "sizes": {"C": 2}}, bare)

    tickets.offer(viewer, viewer.add_image(bare[0]))
    widget._rebuild_file_rows()

    assert [_row_text(row)[0] for row in _rows(widget)] == ["dropped.nd2", "bare.nd2"]
    assert METADATA_KEY not in (viewer.layers[1].metadata or {})
    assert for_viewer(viewer).current.load_id == "bare"


def test_a_drop_settles_the_memory_question_for_its_group(qtbot, monkeypatch) -> None:
    """A group records what it was built as, so Auto is not re-asked on every press.

    The reader's own apply is every drop, every File -> Open and every scripted
    `viewer.open`, so without this a dropped group is the one group whose first
    Update can still offer to rebuild layers for a user who changed nothing.

    What is recorded is what was built and not what was asked for: the snapshot
    carries the request, the layers carry the outcome, and the outcome is what
    the next press has to be consistent with.
    """
    import dask.array as da

    from napari_nd2_loader._files import for_viewer
    from napari_nd2_loader._registry import tickets

    viewer = ViewerModel()
    _widget_for_this_viewer, _same = _panel(qtbot, monkeypatch, viewer=viewer)
    data = [np.zeros((4, 6), np.uint16)]
    snapshot = {"path": "/data/dropped.nd2", "sizes": {"C": 2}, "loaded_channels": [0], "strategy": "eager"}
    tickets.open(viewer, "dropped", "/data/dropped.nd2", snapshot, data)

    tickets.offer(viewer, viewer.add_image(data[0], metadata={METADATA_KEY: {"position_index": 0, "channel_index": 0}}))

    assert for_viewer(viewer).current.resolved_memory == "eager"

    lazy = [da.zeros((4, 6), dtype=np.uint16)]
    lazy_snapshot = dict(snapshot, path="/data/lazy.nd2", strategy="lazy")
    tickets.open(viewer, "lazy-drop", "/data/lazy.nd2", lazy_snapshot, lazy)

    tickets.offer(viewer, viewer.add_image(lazy[0], metadata={METADATA_KEY: {"position_index": 0, "channel_index": 0}}))

    assert for_viewer(viewer).current.resolved_memory == "lazy"

    # The case that tells the request from the outcome: asked for eager, fell
    # back to lazy, so the layers are dask and lazy is what gets recorded.
    fell_back = [da.zeros((4, 6), dtype=np.uint16)]
    asked_snapshot = dict(snapshot, path="/data/asked.nd2", strategy="eager")
    tickets.open(viewer, "asked", "/data/asked.nd2", asked_snapshot, fell_back)

    tickets.offer(
        viewer, viewer.add_image(fell_back[0], metadata={METADATA_KEY: {"position_index": 0, "channel_index": 0}})
    )

    assert for_viewer(viewer).current.resolved_memory == "lazy", "it recorded the request instead of the result"
