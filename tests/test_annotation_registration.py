"""What the panel says about annotations, and what it refuses to decide for you.

This plugin never modifies a layer it did not load. With several positions loaded
there is no decidable answer to which image a drawn mask belongs to, so any
linking would be guessing, and a plugin that guesses about someone's annotations
is worse than one that says nothing.

What is left is a statement of fact rather than a refusal: these layers are not
transformed with ND2 images, so changing the coordinate mode may pull apart a
pair that does belong together. Neither direction is exempt. An annotation drawn
while the image was in microns is stored in its own data space at scale 1, which
is a micron position, so returning the image to pixels moves the image out from
under it exactly as the other direction does.

Run against a real ``ViewerModel`` and real napari layers, because the six
annotation kinds and their type names are napari's answer rather than ours.
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import make_nd2_class, patch_nd2_file

VOXEL = (2.0, 0.5, 0.5)

#: One minimal instance of each of the six kinds napari calls an annotation,
#: each built through the installed napari rather than assumed.
ANNOTATION_MAKERS = {
    "labels": lambda v: v.add_labels(np.zeros((4, 8, 6), np.int32), name="drawn"),
    "points": lambda v: v.add_points([[0, 1, 1], [1, 2, 2]], name="drawn"),
    "shapes": lambda v: v.add_shapes([np.array([[0, 0, 0], [0, 0, 3], [0, 3, 3], [0, 3, 0]])], name="drawn"),
    "vectors": lambda v: v.add_vectors(np.zeros((1, 2, 3)), name="drawn"),
    "tracks": lambda v: v.add_tracks(np.array([[0, 0, 1, 1], [0, 1, 2, 2]]), name="drawn"),
    "surface": lambda v: v.add_surface(
        (np.array([[0, 0, 0], [0, 0, 4], [0, 4, 0]], float), np.array([[0, 1, 2]])), name="drawn"
    ),
}


@pytest.fixture(autouse=True)
def _reset_toggle():
    original = _settings.use_physical_scale()
    yield
    _settings.set_use_physical_scale(original)


def _loaded(qtbot, monkeypatch, voxel=VOXEL, *, physical=False):
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(np.zeros((4, 8, 6), np.uint16), ("Z", "Y", "X"), voxel=voxel, channel_names=()),
    )
    _settings.set_use_physical_scale(physical)
    viewer = ViewerModel()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget._units_physical_radio.setChecked(physical)
    widget.set_path("sample.nd2")
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()
    return widget, viewer


def _select_ours(widget, viewer):
    """Adding any layer selects it, so re-select ours before pressing the button."""
    viewer.layers.selection.select_only(viewer.layers[0])


class TestTheFlipWithAnnotationsPresent:
    @pytest.mark.parametrize("kind", sorted(ANNOTATION_MAKERS))
    @pytest.mark.parametrize(
        ("physical", "expected"), [(True, VOXEL), (False, (1.0, 1.0, 1.0))], ids=["to_microns", "to_pixels"]
    )
    def test_the_flip_goes_ahead_in_both_directions(self, qtbot, monkeypatch, kind, physical, expected) -> None:
        """Both directions apply with any annotation kind present.

        Neither is exempt: pixels is as capable of pulling a pair apart as microns.
        """
        widget, viewer = _loaded(qtbot, monkeypatch, physical=not physical)
        ANNOTATION_MAKERS[kind](viewer)
        widget._notify = lambda _m: None

        _select_ours(widget, viewer)
        (widget._units_physical_radio if physical else widget._units_pixels_radio).setChecked(True)
        widget._update_into_napari()

        assert tuple(viewer.layers[0].scale) == expected

    def test_the_annotation_layer_itself_is_never_touched(self, qtbot, monkeypatch) -> None:
        widget, viewer = _loaded(qtbot, monkeypatch)
        points = viewer.add_points([[0, 1, 1], [1, 2, 2]], name="drawn")
        before_data = np.array(points.data, copy=True)
        widget._notify = lambda _m: None

        _select_ours(widget, viewer)
        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert tuple(points.scale) == (1.0, 1.0, 1.0)
        np.testing.assert_array_equal(points.data, before_data)


class TestTheWarningLine:
    @pytest.mark.parametrize("kind", sorted(ANNOTATION_MAKERS))
    def test_every_kind_raises_it(self, qtbot, monkeypatch, kind) -> None:
        """All six of napari's annotation kinds, not the three anyone thinks of.

        The wording says "may" because the plugin does not know which image the
        layer belongs to; it has to survive the case where it belongs to another file.
        """
        widget, viewer = _loaded(qtbot, monkeypatch)
        ANNOTATION_MAKERS[kind](viewer)

        message = widget._annotation_warning.message()
        assert message, f"{kind} raised no warning"
        expected_kind = "masks (Labels)" if kind == "labels" else kind.capitalize()
        assert expected_kind in message
        assert "1 drawn layer" in message
        assert "move an image out from under" in message
        assert "do not follow" in message or "does not follow" in message

    def test_it_appears_on_insert_and_goes_on_remove(self, qtbot, monkeypatch) -> None:
        """Empty before, counted while present, empty again after; an Image is not counted.

        Fired through the real ``inserted`` event on a live open widget, which is also
        the control against the listeners being released too early.
        """
        widget, viewer = _loaded(qtbot, monkeypatch)
        warning = widget._annotation_warning
        assert warning.message() == ""

        viewer.add_image(np.zeros((4, 8, 6), np.uint16), name="another")
        assert warning.message() == ""

        points = viewer.add_points([[0, 1, 1]], name="drawn")
        assert "1 drawn layer" in warning.message()

        labels = viewer.add_labels(np.zeros((4, 8, 6), np.int32), name="l")
        assert "2 drawn layers" in warning.message()
        assert "masks (Labels)" in warning.message()

        viewer.layers.remove(points)
        assert "1 drawn layer" in warning.message()

        viewer.layers.remove(labels)
        assert warning.message() == ""

    def test_loading_in_microns_with_annotations_present_says_so(self, qtbot, monkeypatch) -> None:
        """The load moves the image the same way the button does, so it says so too."""
        widget, viewer = _loaded(qtbot, monkeypatch)
        viewer.add_points([[0, 1, 1]], name="drawn")
        notes: list[str] = []
        widget._notify = notes.append

        widget._units_physical_radio.setChecked(True)
        widget._load_into_napari()

        assert any("drawn layer" in note for note in notes), notes


class TestTheListenersAreReleased:
    """A dock opened and closed repeatedly must not leave callbacks behind.

    napari keeps the viewer alive across open and close cycles, so each cycle
    that does not disconnect leaves another live callback on it.
    """

    def _counts(self, viewer):
        events = viewer.layers.events
        return len(events.inserted.callbacks), len(events.removed.callbacks)

    def test_twenty_open_and_close_cycles_leave_nothing_behind(self, qtbot, monkeypatch) -> None:
        """The warning-line lifecycle test is the control against disconnecting too early."""
        widget, viewer = _loaded(qtbot, monkeypatch)
        widget.close()
        settled = self._counts(viewer)

        for _ in range(20):
            panel = ND2ReaderWidget(viewer)
            qtbot.addWidget(panel)
            panel.close()

        assert self._counts(viewer) == settled
