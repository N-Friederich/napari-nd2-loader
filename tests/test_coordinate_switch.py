"""The coordinate switch, and the rule that it is the whole group or none of it.

A file loaded as fifteen layers is one overlay. Half of it in microns beside half
in pixels is not a partial answer, it is a wrong geometry, and it is wrong in the
one direction a microscopy plugin cannot afford: everything measured off those
layers is out by the voxel size.

Three doors reach that state and all three are driven here, on the panel as
napari really builds it, which is behind a ``PublicOnlyProxy``:

* the units radio through Update, over an array somebody resized in napari's
  console;
* the same press over a layer whose stored voxel size is not its own length;
* the px and µm buttons, which run the same loop from a slot with no boundary
  above it.

And the two controls that decide which mode a press is even in:

* a drop hydrates as what the drop BUILT, which is always pixels;
* the radio is the one authority a press reads, because the radio and the
  per-viewer setting are deliberately allowed to disagree.
"""

from __future__ import annotations

import math
import contextlib

import numpy as np
import pytest
from napari.layers import Image
from napari.components import ViewerModel
from napari.utils._proxies import PublicOnlyProxy
from napari.layers.base.base import Layer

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


def _panel(qtbot, monkeypatch, *, positions: int = 3, channels: int = 3, name: str = "sample.nd2"):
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
    widget = ND2ReaderWidget(PublicOnlyProxy(viewer))
    qtbot.addWidget(widget)
    widget.show()
    said: list[str] = []
    widget._notify = said.append
    widget.set_path(name)
    widget._memory_eager_radio.setChecked(True)
    return widget, viewer, said


def _tick(boxes, wanted) -> None:
    for index, box in enumerate(boxes):
        box.setChecked(index in wanted)


def _load(widget, positions=(0,), channels=(0, 1)):
    _tick(widget._position_checkboxes, set(positions))
    _tick(widget._channel_checkboxes, set(channels))
    widget._update_button.click()


def _group(widget):
    entry = widget._entry()
    return [] if entry is None else list(entry.layers(widget.viewer))


def _scales(widget):
    return [tuple(float(value) for value in layer.scale) for layer in _group(widget)]


def _modes(widget):
    return [registry.recipe_of(widget.viewer, layer).coordinate_mode for layer in _group(widget)]


def _break_the_array(layer) -> None:
    """The one route into this state: ``ndarray.resize`` in napari's console.

    Same total size, so numpy does not reallocate and the array OBJECT survives.
    That is what makes ``registry.data_replaced`` answer False, which is what lets
    the press reach the layer at all.
    """
    array = layer.data
    array.resize(array.size, refcheck=False)


class TestTheTransformIsWholeOrNothing:
    """The units radio through Update, which is what "press Microns" means."""

    @pytest.mark.parametrize("victim", [0, 1], ids=["first-in-the-walk", "second-in-the-walk"])
    def test_a_resized_array_refuses_the_whole_group(self, qtbot, monkeypatch, victim) -> None:
        """Both orderings, because the loop walks the group and stops where it fails.

        A layer refused in second place must leave the first one where it was.
        """
        widget, _viewer, said = _panel(qtbot, monkeypatch)
        _load(widget)
        layers = _group(widget)
        assert len(layers) == 2
        _break_the_array(layers[victim])

        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        assert _scales(widget) == [(1.0, 1.0, 1.0)] * 2, "no layer moved"
        assert _modes(widget) == ["pixel"] * 2, "no recipe was rewritten"
        assert not widget._units_physical_radio.isChecked(), "the radio shows what was applied"
        assert widget._settings.use_physical_scale is False, "and so does the setting"
        assert any(layers[victim].name in message for message in said), said
        assert any("changed outside this plugin" in message for message in said), said

    def test_a_stored_scale_that_does_not_describe_the_layer_refuses_the_group(self, qtbot, monkeypatch) -> None:
        """A stored voxel size shorter than the layer refuses the group, out loud.

        The layer is not skipped over: nothing around it moves, the panel names
        it, and the press settles rather than being offered again.
        """
        widget, _viewer, said = _panel(qtbot, monkeypatch)
        _load(widget)
        layers = _group(widget)
        layers[0].metadata["physical_scale"] = (2.0, 0.5)

        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        assert _scales(widget) == [(1.0, 1.0, 1.0)] * 2
        assert _modes(widget) == ["pixel"] * 2
        assert any("changed outside this plugin" in message for message in said), said

        said.clear()
        widget._update_button.click()
        assert said == [], "the panel settled rather than offering the same press again"
        assert not widget._update_button.isEnabled()

    def test_the_pixel_direction_refuses_too_and_leaves_the_radio_in_microns(self, qtbot, monkeypatch) -> None:
        """Setting ANY scale re-slices the array, so the safe direction is not safe.

        And the control goes back to microns rather than to pixels, because
        microns is what the layers are actually in.
        """
        widget, _viewer, said = _panel(qtbot, monkeypatch)
        _load(widget)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert _scales(widget) == [(2.0, 0.5, 0.5)] * 2, "the group really is in microns"

        _break_the_array(_group(widget)[0])
        said.clear()
        widget._units_pixels_radio.setChecked(True)
        widget._update_button.click()

        assert _scales(widget) == [(2.0, 0.5, 0.5)] * 2, "nothing moved"
        assert _modes(widget) == ["physical"] * 2
        assert widget._units_physical_radio.isChecked(), "the radio shows what the layers are in"
        assert widget._settings.use_physical_scale is False, "per-file radio never mutates the session default"
        assert any("pixels" in message for message in said), said


class TestSingleUnitsDoor:
    """No separate px|µm button door exists; units switch solely through Load/Update."""

    def test_px_um_segments_and_button_door_are_gone(self, qtbot, monkeypatch) -> None:
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
        assert not hasattr(widget, "_unit_px_button")
        assert not hasattr(widget, "_unit_um_button")
        assert not hasattr(widget, "_apply_scale_to_group")
        assert not hasattr(widget, "_put_units_control")

    def test_browsing_already_open_path_switches_to_that_row_without_stomp(self, qtbot, monkeypatch) -> None:
        """Browse on an already-open path shows its row and remembered units."""
        widget, viewer, _said = _panel(qtbot, monkeypatch, name="a.nd2")
        widget._units_physical_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        entry_a = for_viewer(viewer).entries()[0]
        assert entry_a.selection.units == "physical"

        widget.set_path("b.nd2")
        widget._units_pixels_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        assert widget._units_pixels_radio.isChecked()

        # Browse back to a.nd2: switches cleanly to row A, keeps µm, nothing to update.
        widget.set_path("a.nd2")
        assert for_viewer(viewer).current is entry_a
        assert widget._units_physical_radio.isChecked()
        assert not widget._current_plan(), widget._current_plan().summary()

    def test_held_back_update_snaps_radio_and_row_back_to_applied_units(self, qtbot, monkeypatch) -> None:
        """A held-back Update must not leave refused units on the radio or row."""
        widget, _viewer, _said = _panel(qtbot, monkeypatch, name="a.nd2")
        _load(widget, positions=(0,), channels=(0, 1, 2))
        entry_a = widget._entry()
        # Take over channel 0 in the console while keeping channel 1 and unticking channel 2.
        # Channel 2's removal is independent (keeps Update enabled); channel 1's rescale is held back.
        ch0 = next(layer for layer in _group(widget) if layer.metadata[METADATA_KEY]["channel_index"] == 0)
        ch0.data = np.zeros_like(ch0.data)

        widget._units_physical_radio.setChecked(True)
        _tick(widget._channel_checkboxes, {0, 1})
        assert widget._update_button.isEnabled(), widget._update_preview_label.text()
        widget._update_button.click()

        assert entry_a.selection.units == "pixel", "refused units must not be stored in the row"
        assert widget._units_pixels_radio.isChecked(), "radio must snap back to pixel"
        # Visiting another file and returning must still show pixels.
        widget.set_path("b.nd2")
        _load(widget, positions=(0,), channels=(0,))
        widget._show_entry(entry_a)
        assert widget._units_pixels_radio.isChecked()

    def test_reopened_dock_hydrates_from_current_row(self, qtbot, monkeypatch) -> None:
        """Closing and reopening the dock shows the active row's file, ticks and units."""
        widget, viewer, _said = _panel(qtbot, monkeypatch, name="a.nd2")
        widget._units_physical_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        entry_a = for_viewer(viewer).entries()[0]

        widget.set_path("b.nd2")
        widget._units_pixels_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0, 1))
        widget._show_entry(entry_a)
        widget.close()

        reopened = ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(reopened)
        reopened.show()

        assert reopened._path == entry_a.path
        assert reopened._units_physical_radio.isChecked()
        assert not reopened._current_plan(), reopened._current_plan().summary()
        # b.nd2's newest layer is still the active selection, so the state line describes b.nd2.
        assert "b.nd2" in reopened._layer_state_label.text()
        viewer.layers.selection.active = entry_a.layers(viewer)[0]
        assert "a.nd2" in reopened._layer_state_label.text()

    def test_refused_lazy_read_updates_strategy_survives_switch_and_leaves_no_empty_row(
        self, qtbot, monkeypatch
    ) -> None:
        """Refused lazy read updates strategy, persists on switch, and leaves no empty row."""
        from napari_nd2_loader._core import LazyUnavailableError

        widget, viewer, _said = _panel(qtbot, monkeypatch, name="broken.nd2")
        widget._memory_lazy_radio.setChecked(True)
        widget.hide()  # headless: _confirm_eager_after_lazy_failure raises LazyUnavailableError

        def no_dask(self, *a, **kw):
            raise RuntimeError("unsupported layout")

        monkeypatch.setattr(widget_module.nd2.ND2File, "to_dask", no_dask)
        with pytest.raises(LazyUnavailableError):
            widget._update_into_napari()

        assert "unsupported layout" in widget._strategy_label.text()
        assert len(for_viewer(viewer)) == 0, "refused first load must not leave a stray empty row"

        # If a row DOES exist and lazy fails later, switching away and back remembers the failure.
        widget.show()
        monkeypatch.setattr(widget, "_confirm_eager_after_lazy_failure", lambda _n: True)
        widget._update_into_napari()
        entry_broken = for_viewer(viewer).entries()[0]
        assert entry_broken.lazy_failure == "unsupported layout"

        widget.set_path("other.nd2")
        widget._memory_eager_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        widget._show_entry(entry_broken)
        assert widget._lazy_failure == "unsupported layout"
        assert "unsupported layout" in widget._strategy_label.text()

    def test_redrop_never_overwrites_remembered_selection_of_unloaded_row(self, qtbot, monkeypatch) -> None:
        """Re-dropping a path whose row has no layers adds a new row instead of clobbering it."""
        widget, viewer, _said = _panel(qtbot, monkeypatch, name="sample.nd2")
        widget._units_physical_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        original_entry = for_viewer(viewer).entries()[0]
        assert original_entry.selection.units == "physical"
        assert original_entry.selection.channels == (0,)

        # Delete its layers so the row is unloaded.
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        assert not original_entry.is_loaded(viewer)

        # Simulate a drop of the same file via note_read.
        dropped_layer = viewer.add_image(np.zeros((3, 8, 8), np.uint16), name="sample_ch0")
        _files.note_read(
            viewer,
            original_entry.path,
            {
                "path": original_entry.path,
                "sizes": {"C": 2, "Z": 3, "Y": 8, "X": 8},
                "axes": ["C", "Z", "Y", "X"],
                "loaded_channels": [0, 1],
                "strategy": "eager",
            },
            "drop-load-id",
            [dropped_layer],
        )

        assert len(for_viewer(viewer)) == 2
        assert original_entry.selection.units == "physical"
        assert original_entry.selection.channels == (0,)

    def test_mixed_units_and_right_aligned_t_vs_z_are_named_and_clear_07_scale_bar(self, qtbot, monkeypatch) -> None:
        """Mixed units are named in the state line and scale_bar.unit is None on napari 0.7."""
        real_is_07 = not widget_module._scale_bar_reads_layer_units()
        synced: list[str | None] = []
        widget, viewer, _said = _panel(qtbot, monkeypatch, name="a.nd2")
        real_sync = widget._sync_scale_bar_unit

        def spy_sync(unit: str | None) -> None:
            synced.append(unit)
            if real_is_07:
                real_sync(unit)

        monkeypatch.setattr(widget, "_sync_scale_bar_unit", spy_sync)

        def last_scale_bar_unit() -> str | None:
            assert synced, "expected _sync_scale_bar_unit to be called"
            if real_is_07:
                assert viewer.scale_bar.unit == synced[-1]
            return synced[-1]

        widget._units_physical_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        layer_a = viewer.layers[0]
        assert last_scale_bar_unit() == "um"

        # Second file in pixels -> mixed viewer.
        widget.set_path("b.nd2")
        widget._units_pixels_radio.setChecked(True)
        _load(widget, positions=(0,), channels=(0,))
        layer_b = viewer.layers[-1]

        assert "Mixed units" in widget._layer_state_label.text()
        assert last_scale_bar_unit() is None
        # Clicking layer A or layer B must NOT flip scale_bar.unit on 0.7!
        viewer.layers.selection.select_only(layer_a)
        widget._update_layer_state_label()
        assert last_scale_bar_unit() is None
        assert "Mixed units" in widget._layer_state_label.text()

        viewer.layers.selection.select_only(layer_b)
        widget._update_layer_state_label()
        assert last_scale_bar_unit() is None

        # Switch B to µm too -> viewer agrees again!
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert "Mixed units" not in widget._layer_state_label.text()
        assert last_scale_bar_unit() == "um"

        # Right-aligned mismatch: (T, Y, X) in µm beside (Z, Y, X) in µm.
        t_data = np.zeros((4, 8, 8), dtype=np.uint16)
        patch_nd2_file(
            monkeypatch,
            widget_module,
            make_nd2_class(t_data, ("T", "Y", "X"), voxel=(None, 0.5, 0.5), channel_names=("GFP",)),
        )
        widget.set_path("timelapse2d.nd2")
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert "Mixed units" in widget._layer_state_label.text()
        assert "time axis (T) and a Z axis" in widget._layer_state_label.text()
        assert last_scale_bar_unit() is None


class TestRgbLayersStayTransformable:
    """An RGB layer is one axis wider than it is, by design: ndim 3, data.ndim 4.

    The preflight has to allow that one extra axis without letting a genuinely
    mis-shaped array through, and nothing else in the suite switches units on an
    RGB layer.
    """

    def test_a_healthy_rgb_layer_is_transformable(self) -> None:
        layer = Image(np.zeros((3, 8, 8, 3), np.uint8), rgb=True, name="colour")
        layer.metadata["physical_scale"] = (2.0, 0.5, 0.5)
        assert layer.ndim == 3 and layer.data.ndim == 4
        assert ND2ReaderWidget._untransformable_in_group([layer]) == []
        layer.scale = (2.0, 0.5, 0.5)
        assert tuple(float(value) for value in layer.scale) == (2.0, 0.5, 0.5)

        # And the extra axis does not hide a resized array from the preflight.
        _break_the_array(layer)
        blocked = ND2ReaderWidget._untransformable_in_group([layer])
        assert [name for name, _why in blocked] == ["colour"]
        assert "changed outside this plugin" in blocked[0][1], blocked


class TestWhichModeAPressIsIn:
    """The two controls that decide it, and which of them a press reads."""

    def test_the_radio_is_the_authority_a_press_reads(self, qtbot, monkeypatch) -> None:
        """``_show_entry`` puts a row's remembered units back on the radio with every
        signal blocked, deliberately, so that showing a file does not rewrite the
        viewer's setting. The radio and the setting can therefore disagree, and a
        press reads the radio: reading the setting would build a micron layer into
        a group of pixel layers while the panel said "Pixels" throughout.
        """
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
        _load(widget)
        assert _scales(widget) == [(1.0, 1.0, 1.0)] * 2

        # What a row switch away and back leaves behind, without going through one.
        widget._settings.use_physical_scale = True
        assert not widget._units_physical_radio.isChecked(), "the panel still reads Pixels"

        _tick(widget._channel_checkboxes, {0, 1, 2})
        widget._update_button.click()

        assert _scales(widget) == [(1.0, 1.0, 1.0)] * 3, "one geometry for the whole group"
        assert _modes(widget) == ["pixel"] * 3

    def test_a_row_switch_still_does_not_rewrite_the_viewers_setting(self, qtbot, monkeypatch) -> None:
        """Per-file units: toggling or updating one row never mutates the session default."""
        widget, viewer, _said = _panel(qtbot, monkeypatch)
        _load(widget)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert widget._settings.use_physical_scale is False, (
            "switching one file to µm leaves the session default pixels"
        )

        widget.set_path("other.nd2")
        assert widget._units_pixels_radio.isChecked(), "a newly opened file seeds from the session default (pixels)"
        _load(widget, channels=(0,))
        first = for_viewer(viewer).entries()[0]
        widget._show_entry(first)

        assert widget._units_physical_radio.isChecked(), "the first row's own units are back on the radio"
        assert widget._settings.use_physical_scale is False, "and the viewer's session default was left alone"

    def test_open_typed_path_seeds_new_file_from_session_default_not_previous_row(
        self, qtbot, monkeypatch, tmp_path
    ) -> None:
        """Pressing Open on file B after switching file A to µm loads B in pixels and preserves A's row."""
        file_a = tmp_path / "a.nd2"
        file_b = tmp_path / "b.nd2"
        file_a.write_bytes(b"nd2")
        file_b.write_bytes(b"nd2")
        widget, viewer, _said = _panel(qtbot, monkeypatch)
        widget.set_path(str(file_a))
        _load(widget)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert widget._units_physical_radio.isChecked()

        widget._file_edit.setText(str(file_b))
        widget._open_typed_path()

        assert widget._units_pixels_radio.isChecked(), "file B must open in pixels (session default)"
        entries = for_viewer(viewer).entries()
        assert len(entries) == 2
        assert entries[0].selection.units == "physical", "leaving row A kept its µm selection"
        assert entries[1].selection.units == "pixel", "new row B recorded pixel selection"

    @pytest.mark.parametrize("physical", [True, False], ids=["to-um", "to-pixels"])
    def test_moving_it_fires_no_handler_in_either_direction(self, qtbot, monkeypatch, physical) -> None:
        """Both radios blocked before either is set, and the session default is never touched.

        They are one exclusive ``QButtonGroup``, so checking the first unchecks
        the second, and blocking them one at a time leaves the second unblocked
        while that happens. The handler it would fire runs
        ``_update_result_shape_labels`` from inside a half-hydrated prefill, which
        is the one thing the blocking exists to prevent.
        """
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
        widget._settings.use_physical_scale = not physical
        widget._set_units_radio(not physical)

        fired: list[bool] = []
        widget._units_physical_radio.toggled.disconnect()
        widget._units_physical_radio.toggled.connect(lambda: fired.append(True))

        widget._set_units_radio(physical)

        assert fired == [], f"the units handler fired {len(fired)} time(s)"
        assert widget._units_physical_radio.isChecked() is physical
        assert widget._settings.use_physical_scale is (not physical), "moving the per-file radio must not alter setting"


class TestADropHydratesAsWhatItBuilt:
    """The reader writes ``coordinate_mode="pixel"`` for every layer it returns."""

    def test_a_drop_puts_the_units_control_back_to_pixels(self, qtbot, monkeypatch) -> None:
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
        widget._settings.use_physical_scale = True
        _load(widget)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert widget._units_physical_radio.isChecked(), "the panel is sitting in microns"

        widget.prefill(
            {
                "path": "dropped.nd2",
                "sizes": {"C": 2, "Z": 3, "Y": 8, "X": 8},
                "dtype": "uint16",
                "axes": ["C", "Z", "Y", "X"],
                "voxel_um": {"Z": 2.0, "Y": 0.5, "X": 0.5},
                "channel_names": ["ch0", "ch1"],
                "position_names": [],
                "loaded_channels": [0, 1],
            }
        )

        assert widget._units_pixels_radio.isChecked(), "the drop built pixels, so the panel says pixels"
        assert widget._settings.use_physical_scale is True, "prefill does not clobber the viewer's session default"

    def test_adding_a_layer_in_microns_passes_um_units_directly_to_add_image(self, qtbot, monkeypatch) -> None:
        """Layers added while a file is in µm arrive with um units immediately (no inconsistent-units toast)."""
        widget, viewer, _said = _panel(qtbot, monkeypatch)
        seen_on_insert: list[tuple[str, ...]] = []

        def on_insert(event) -> None:
            layer = event.value
            seen_on_insert.append(tuple(str(u) for u in layer.units))

        viewer.layers.events.inserted.connect(on_insert)
        try:
            _load(widget, channels=(0,))
            assert len(seen_on_insert) == 1
            assert all("pixel" in u for u in seen_on_insert[0]), seen_on_insert

            widget._units_physical_radio.setChecked(True)
            widget._update_button.click()
            seen_on_insert.clear()

            _tick(widget._channel_checkboxes, {0, 1})
            widget._update_button.click()
            assert len(seen_on_insert) == 1
            assert all("micrometer" in u or "um" in u for u in seen_on_insert[0]), (
                f"new layer must enter with micrometre units immediately, got {seen_on_insert}"
            )
        finally:
            viewer.layers.events.inserted.disconnect(on_insert)


class TestTheCommitRollsBackToo:
    """The half a preflight cannot do.

    ``_untransformable_in_group`` refuses a group it can SEE will fail, before
    anything moves. What it cannot close is a failure that arrives during the
    loop, after it has already said yes. Driven with the real ``Layer.scale``
    property made to raise for one layer of a group every layer of which passed
    the preflight.

    The two doors do NOT share an apply loop -- the Update one also writes the
    recipes -- so both are driven here rather than one standing in for the other.
    """

    @staticmethod
    @contextlib.contextmanager
    def _scale_raises_for(target, message="the scale setter said no"):
        """Make ``layer.scale = ...`` raise for ONE object, at the real property."""
        original = Layer.scale
        seen: list[str] = []

        def setter(self, value):
            seen.append(str(getattr(self, "name", "?")))
            if self is target:
                raise RuntimeError(message)
            original.fset(self, value)

        Layer.scale = property(original.fget, setter, original.fdel, original.__doc__)
        try:
            yield seen
        finally:
            Layer.scale = original

    @staticmethod
    def _state(widget):
        """Every surface a failed press must leave exactly as it found it."""
        entry = widget._entry()
        group = list(entry.layers(widget.viewer)) if entry is not None else []
        return {
            "layers": [
                (
                    str(layer.name),
                    id(layer),
                    id(layer.data),
                    tuple(float(v) for v in layer.scale),
                    ((layer.metadata or {}).get(METADATA_KEY) or {}).get("coordinate_mode"),
                    (lambda r: None if r is None else (r.coordinate_mode, tuple(float(v) for v in r.scale)))(
                        registry.recipe_of(widget.viewer, layer)
                    ),
                )
                for layer in group
            ],
            "viewer": [(id(layer), str(layer.name)) for layer in widget.viewer.layers],
            "radio": widget._units_physical_radio.isChecked(),
            "setting": widget._settings.use_physical_scale,
            "row_units": None if entry is None else entry.selection.units,
            "preview": widget._update_preview_label.text(),
            "batching": widget._batching,
        }

    def _group_in(self, qtbot, monkeypatch, physical):
        widget, _viewer, said = _panel(qtbot, monkeypatch)
        _load(widget)
        if physical:
            widget._units_physical_radio.setChecked(True)
            widget._update_button.click()
        layers = _group(widget)
        assert len(layers) == 2
        assert ND2ReaderWidget._untransformable_in_group(layers) == [], "every layer must PASS the preflight"
        said.clear()
        return widget, layers, said

    @pytest.mark.parametrize("to_physical", [True, False], ids=["to-um", "to-pixels"])
    def test_the_update_door_puts_every_layer_back(self, qtbot, monkeypatch, to_physical) -> None:
        widget, layers, said = self._group_in(qtbot, monkeypatch, physical=not to_physical)
        victim = layers[1]
        before = self._state(widget)

        with self._scale_raises_for(victim) as seen:
            (widget._units_physical_radio if to_physical else widget._units_pixels_radio).setChecked(True)
            widget._update_button.click()

        assert seen[:2] == [str(layers[0].name), str(victim.name)], seen
        assert self._state(widget) == before, "a failed coordinate change left state behind"
        assert len(said) == 1, said
        assert victim.name in said[0] and ("micrometres" in said[0] or "pixels" in said[0]), said
        assert "could not be read as an ND2 file" not in said[0], said

        # And the panel still works.
        (widget._units_physical_radio if to_physical else widget._units_pixels_radio).setChecked(True)
        widget._update_button.click()
        wanted = (2.0, 0.5, 0.5) if to_physical else (1.0, 1.0, 1.0)
        assert _scales(widget) == [wanted] * 2


class TestARefusalDoesNotLeaveTheModeInTheRow:
    """The row is the third place the answer is kept, and a refusal has to reach it.

    ``_apply_update`` writes ``entry.selection = self._selection_now()`` at the
    top, from the radio, before the plan is computed, and ``_show_entry`` puts a
    row's units back on the radio. A refusal that snaps only the radio and the
    per-viewer setting therefore re-lights µm over pixel layers as soon as the
    user switches rows and back: "the panel settles" has to hold across two rows,
    not only within one.
    """

    def test_a_refused_switch_survives_a_row_switch(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _panel(qtbot, monkeypatch)
        _load(widget)
        entry = widget._entry()
        _break_the_array(_group(widget)[0])

        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert entry.selection.units == "pixel", "the row went back with the radio"

        widget.set_path("other.nd2")
        _load(widget, channels=(0,))
        assert widget._entry() is not entry
        widget._show_entry(entry)

        assert not widget._units_physical_radio.isChecked(), "back on the row, still pixels"
        assert not widget._update_button.isEnabled(), widget._update_preview_label.text()
        assert _scales(widget) == [(1.0, 1.0, 1.0)] * 2
        assert all(layer in list(viewer.layers) for layer in _group(widget))

    def test_the_prefill_refreshes_the_line_under_the_button_after_moving_the_units(self, qtbot, monkeypatch) -> None:
        """Everything ``prefill`` does changes what the line under the button says:
        the ticks, the file, and the units control. The rebuild of the tick lists
        fires handlers that refresh that line while the radio is still on the
        previous file's units, so the refresh after the units move is the only one
        that sees what the drop built.

        THE ORDER IS THE CONTRACT, so the order is what is asserted. The stale
        SENTENCE itself needs a row holding layers the real reader built, with the
        recipes the real reader writes; hand-built stand-ins make the line read
        "2 to reload in place", which is a different thing and would pin nothing.
        """
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
        _load(widget)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        order: list[str] = []
        real_units = widget._set_units_radio
        real_refresh = widget._refresh_update_button
        widget._set_units_radio = lambda physical, **kw: (order.append("units"), real_units(physical, **kw))[1]
        widget._refresh_update_button = lambda: (order.append("refresh"), real_refresh())[1]

        widget.prefill(
            {
                "path": "dropped.nd2",
                "sizes": {"C": 2, "Z": 3, "Y": 8, "X": 8},
                "dtype": "uint16",
                "axes": ["C", "Z", "Y", "X"],
                "voxel_um": {"Z": 2.0, "Y": 0.5, "X": 0.5},
                "channel_names": ["ch0", "ch1"],
                "position_names": [],
                "loaded_channels": [0, 1],
            }
        )

        # The order runs ['refresh', 'refresh', 'refresh', 'units', 'refresh']:
        # the first three are the tick rebuild's own handlers, all of them running
        # while the radio still says microns. Only the last one sees the units the
        # drop built.
        assert "units" in order, order
        last_units = len(order) - 1 - order[::-1].index("units")
        assert "refresh" in order[last_units:], (
            f"nothing recomputed the line under the button after the units moved: {order}"
        )
        assert order[-1] == "refresh", f"and it has to be the last thing prefill does: {order}"


class TestTheFlipShowsTheCurrentPlane:
    """napari re-slices a units change with the world units it last sliced under.

    It keeps those per layer and refreshes them only when the dims drive a
    slice. ``layer.units`` going pixel to µm re-slices at once through
    ``Layer.refresh`` with the stale ones, and the conversion it then applies
    sends step 2 to data index 2,000,000 (an empty slice, a black canvas) in the
    micron direction and to index 0.000002 (plane 0, the wrong plane, silently)
    in the pixel direction, on napari 0.7.0, 0.8.0 and 0.9.0. So the assertions
    are on the plane napari holds, not on the scale numbers, which are right
    either way.
    """

    @staticmethod
    def _shown(layer):
        return np.asarray(layer._slice.image.view)

    def test_both_directions_keep_the_slider_plane(self, qtbot, monkeypatch) -> None:
        widget, viewer, _ = _panel(qtbot, monkeypatch, positions=1, channels=1)
        _load(widget, positions=(0,), channels=(0,))
        (layer,) = _group(widget)
        viewer.dims.set_current_step(0, 2)
        assert np.array_equal(self._shown(layer), layer.data[2]), "the fixture must start on plane 2"

        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert tuple(float(v) for v in layer.scale) == (2.0, 0.5, 0.5)
        assert np.array_equal(self._shown(layer), layer.data[2]), "µm: napari held an empty placeholder slice"

        widget._units_pixels_radio.setChecked(True)
        widget._update_button.click()
        assert tuple(float(v) for v in layer.scale) == (1.0, 1.0, 1.0)
        assert np.array_equal(self._shown(layer), layer.data[2]), "px: napari held plane 0 instead of plane 2"
