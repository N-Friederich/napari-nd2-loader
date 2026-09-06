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

import napari_nd2._widget as widget_module
from napari_nd2 import _files, _settings
from napari_nd2._files import for_viewer
from napari_nd2._widget import ND2ReaderWidget
from napari_nd2._registry import METADATA_KEY, registry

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
        assert any("dimensional" in message for message in said), said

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
        assert any("stored voxel size" in message for message in said), said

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
        assert widget._settings.use_physical_scale is True
        assert any("pixel coordinates" in message for message in said), said


class TestTheButtonsRunTheSameRule:
    """The px and µm buttons, the second door to one act."""

    @pytest.mark.parametrize("physical", [True, False], ids=["um", "px"])
    def test_a_resized_array_refuses_the_button_too(self, qtbot, monkeypatch, physical) -> None:
        widget, viewer, said = _panel(qtbot, monkeypatch)
        _load(widget)
        if not physical:
            widget._units_physical_radio.setChecked(True)
            widget._update_button.click()
        was = _scales(widget)
        _break_the_array(_group(widget)[0])

        said.clear()
        viewer.layers.selection.clear()
        (widget._unit_um_button if physical else widget._unit_px_button).click()

        assert _scales(widget) == was, "nothing moved"
        assert any("Not switching" in message for message in said), said

    @pytest.mark.parametrize("physical", [True, False], ids=["um", "px"])
    def test_nothing_escapes_the_button_slot(self, qtbot, monkeypatch, physical) -> None:
        """The boundary itself, against a raise the preflight cannot intercept.

        A Qt slot connected straight to ``clicked`` has nothing above it to catch
        an exception, and one escaping there takes the process down rather than
        failing a test.
        """
        widget, viewer, said = _panel(qtbot, monkeypatch)
        _load(widget)

        def explode(*_args, **_kwargs):
            raise RuntimeError("something the preflight cannot see")

        widget._apply_scale_to_group_now = explode
        said.clear()
        viewer.layers.selection.clear()
        (widget._unit_um_button if physical else widget._unit_px_button).click()

        assert any("something the preflight cannot see" in message for message in said), said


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
        assert "needs 4" in blocked[0][1], blocked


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
        """The other half of the same rule: showing a row moves the radio only."""
        widget, viewer, _said = _panel(qtbot, monkeypatch)
        _load(widget)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert widget._settings.use_physical_scale is True

        widget.set_path("other.nd2")
        _load(widget, channels=(0,))
        first = for_viewer(viewer).entries()[0]
        widget._settings.use_physical_scale = False
        widget._show_entry(first)

        assert widget._units_physical_radio.isChecked(), "the row's own units are back on the radio"
        assert widget._settings.use_physical_scale is False, "and the viewer's setting was left alone"

    @pytest.mark.parametrize("physical", [True, False], ids=["to-um", "to-pixels"])
    def test_moving_it_fires_no_handler_in_either_direction(self, qtbot, monkeypatch, physical) -> None:
        """Both radios blocked before either is set, which is not the same thing.

        They are one exclusive ``QButtonGroup``, so checking the first unchecks
        the second, and blocking them one at a time leaves the second unblocked
        while that happens. The handler it would fire runs
        ``_update_result_shape_labels`` from inside a half-hydrated prefill, which
        is the one thing the blocking exists to prevent.

        ``_put_units_control`` is the one helper both refusals and the prefill go
        through, so the radio and the setting moving together is checked here too.
        """
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
        widget._put_units_control(not physical)

        fired: list[bool] = []
        widget._units_physical_radio.toggled.disconnect()
        widget._units_physical_radio.toggled.connect(lambda: fired.append(True))

        widget._put_units_control(physical)

        assert fired == [], f"the units handler fired {len(fired)} time(s)"
        assert widget._units_physical_radio.isChecked() is physical
        assert widget._settings.use_physical_scale is physical


class TestADropHydratesAsWhatItBuilt:
    """The reader writes ``coordinate_mode="pixel"`` for every layer it returns."""

    def test_a_drop_puts_the_units_control_back_to_pixels(self, qtbot, monkeypatch) -> None:
        widget, _viewer, _said = _panel(qtbot, monkeypatch)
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
        assert widget._settings.use_physical_scale is False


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
        assert victim.name in said[0] and ("µm" in said[0] or "pixel coordinates" in said[0]), said
        assert "could not be read as an ND2 file" not in said[0], said

        # And the panel still works.
        (widget._units_physical_radio if to_physical else widget._units_pixels_radio).setChecked(True)
        widget._update_button.click()
        wanted = (2.0, 0.5, 0.5) if to_physical else (1.0, 1.0, 1.0)
        assert _scales(widget) == [wanted] * 2

    @pytest.mark.parametrize("to_physical", [True, False], ids=["to-um", "to-pixels"])
    def test_the_button_door_puts_every_layer_back(self, qtbot, monkeypatch, to_physical) -> None:
        widget, layers, said = self._group_in(qtbot, monkeypatch, physical=not to_physical)
        victim = layers[1]
        before = self._state(widget)
        widget.viewer.layers.selection.clear()

        with self._scale_raises_for(victim) as seen:
            (widget._unit_um_button if to_physical else widget._unit_px_button).click()

        assert seen[:2] == [str(layers[0].name), str(victim.name)], seen
        assert self._state(widget) == before, "a failed coordinate change left state behind"
        assert len(said) == 1, said
        assert victim.name in said[0] and ("µm" in said[0] or "pixel coordinates" in said[0]), said

        widget.viewer.layers.selection.clear()
        (widget._unit_um_button if to_physical else widget._unit_px_button).click()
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
        real_units = widget._put_units_control
        real_refresh = widget._refresh_update_button
        widget._put_units_control = lambda physical: (order.append("units"), real_units(physical))[1]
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

        widget._unit_um_button.click()
        assert tuple(float(v) for v in layer.scale) == (2.0, 0.5, 0.5)
        assert np.array_equal(self._shown(layer), layer.data[2]), "µm: napari held an empty placeholder slice"

        widget._unit_px_button.click()
        assert tuple(float(v) for v in layer.scale) == (1.0, 1.0, 1.0)
        assert np.array_equal(self._shown(layer), layer.data[2]), "px: napari held plane 0 instead of plane 2"
