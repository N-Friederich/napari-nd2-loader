"""Settings are per viewer, so two open viewers do not share one toggle."""

from __future__ import annotations

import gc
import weakref

import pytest

from napari_nd2_loader import _settings


@pytest.fixture(autouse=True)
def _isolate_settings():
    """Each test starts from a clean store and a known default."""
    _settings.reset_for_testing()
    yield
    _settings.reset_for_testing()


class _Viewer:
    """Stand-in for a napari viewer: hashable and weak-referenceable, like ViewerModel."""


def test_the_default_is_pixel_coordinates() -> None:
    """Labels drawn at scale 1 overlay the image unless asked otherwise."""
    assert _settings.get_settings().use_physical_scale is False


def test_two_viewers_do_not_share_a_toggle() -> None:
    """The point of the store: one viewer's choice must not reach another."""
    first, second = _Viewer(), _Viewer()

    _settings.get_settings(first).use_physical_scale = True

    assert _settings.get_settings(first).use_physical_scale is True
    assert _settings.get_settings(second).use_physical_scale is False


def test_a_new_viewer_inherits_the_process_default_then_diverges() -> None:
    """First access copies the default. Later changes are the viewer's own, on one object every lookup returns."""
    _settings.get_settings().use_physical_scale = True

    viewer = _Viewer()
    first = _settings.get_settings(viewer)
    assert first.use_physical_scale is True  # inherited

    _settings.get_settings(viewer).use_physical_scale = False
    assert _settings.get_settings(viewer) is first  # the same object, not a fresh copy of the default
    assert _settings.get_settings(viewer).use_physical_scale is False
    assert _settings.get_settings().use_physical_scale is True  # default untouched


def test_entries_are_released_when_the_viewer_is() -> None:
    """The store must not keep viewers alive or grow for the process lifetime."""
    viewer = _Viewer()
    _settings.get_settings(viewer).use_physical_scale = True
    assert _settings.tracked_viewer_count() == 1

    ref = weakref.ref(viewer)
    del viewer
    for _ in range(3):
        gc.collect()

    assert ref() is None
    assert _settings.tracked_viewer_count() == 0


def test_an_unhashable_viewer_falls_back_to_the_default(monkeypatch) -> None:
    """A viewer that cannot key a mapping still gets working settings.

    ViewerModel is hashable and weak-referenceable on the napari versions this
    plugin supports, but the settings store is not worth crashing a file load
    over if that ever changes.
    """

    class _Unhashable:
        __hash__ = None  # type: ignore[assignment]

    settings = _settings.get_settings(_Unhashable())

    assert settings is _settings.get_settings()


def test_module_level_helpers_address_the_default() -> None:
    """The module-level helpers mean "the default" unless handed a viewer."""
    assert _settings.use_physical_scale() is False

    viewer = _Viewer()
    _settings.set_use_physical_scale(True, viewer)
    assert _settings.use_physical_scale(viewer) is True
    assert _settings.use_physical_scale() is False  # the default is unchanged

    _settings.set_use_physical_scale(True)
    assert _settings.use_physical_scale() is True
    assert _settings.get_settings().use_physical_scale is True
    assert _settings.get_settings(None) is _settings.get_settings()  # a headless caller has no viewer to key on


def test_two_widgets_on_two_viewers_keep_separate_toggles(qtbot, monkeypatch) -> None:
    """The user-visible half: per-viewer session defaults and per-file radios stay isolated.

    ``set_use_physical_scale(..., viewer)`` seeds new panels/rows for that viewer
    only, and toggling a file's radio in one window leaves the other window alone.
    """
    import numpy as np

    import napari_nd2_loader._widget as widget_module

    from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

    data = np.zeros((4, 8, 8), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("Z", "Y", "X"), channel_names=()))

    first_viewer, second_viewer = FakeViewer(), FakeViewer()
    _settings.set_use_physical_scale(True, first_viewer)
    first = widget_module.ND2ReaderWidget(first_viewer)
    qtbot.addWidget(first)

    second = widget_module.ND2ReaderWidget(second_viewer)
    qtbot.addWidget(second)

    assert first._units_physical_radio.isChecked() is True
    assert second._units_physical_radio.isChecked() is False

    # And the choice reaches the layers each widget loads.
    for widget in (first, second):
        widget.set_path("sample.nd2")
        widget._resample_off_radio.setChecked(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

    assert tuple(first_viewer.layers[0].scale) == (2.0, 0.5, 0.5)
    assert tuple(second_viewer.layers[0].scale) == (1.0, 1.0, 1.0)

    # Toggling the per-file radio on one dock leaves the other dock and both session defaults untouched.
    second._units_physical_radio.setChecked(True)
    first._units_pixels_radio.setChecked(True)
    assert first._units_pixels_radio.isChecked() is True
    assert second._units_physical_radio.isChecked() is True
    assert _settings.use_physical_scale(first_viewer) is True
    assert _settings.use_physical_scale(second_viewer) is False


def test_reopening_a_widget_on_the_same_viewer_keeps_its_setting(qtbot) -> None:
    """Session default follows the viewer, so closing and reopening the dock is not a reset."""
    import napari_nd2_loader._widget as widget_module

    from ._fakes import FakeViewer

    viewer = FakeViewer()
    _settings.set_use_physical_scale(True, viewer)
    first = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(first)
    assert first._units_physical_radio.isChecked() is True
    first.close()

    second = widget_module.ND2ReaderWidget(viewer)
    qtbot.addWidget(second)

    assert second._units_physical_radio.isChecked() is True
