"""Regression tests for in-place reloads, per-file controls, gallery stride/refit, and slider clamping."""

from __future__ import annotations

import sys

import nd2
import numpy as np
import pytest
from napari.components import ViewerModel
from napari.utils._proxies import PublicOnlyProxy

import napari_nd2_loader._files as files_module
import napari_nd2_loader._bridge as bridge_module
import napari_nd2_loader._reader as reader_module
import napari_nd2_loader._widget as widget_module
import napari_nd2_loader._display as display_module
import napari_nd2_loader._settings as settings_module
from napari_nd2_loader._core import BASE_BLENDING, STACK_BLENDING
from napari_nd2_loader._widget import ND2ReaderWidget
from napari_nd2_loader._registry import METADATA_KEY, registry

from ._fakes import make_nd2_class, patch_nd2_file


@pytest.fixture(autouse=True)
def _clean_state():
    settings_module.reset_for_testing()
    files_module.reset_for_testing()
    display_module.reset_for_testing()
    bridge_module.reset_for_testing()
    yield
    settings_module.reset_for_testing()
    files_module.reset_for_testing()
    display_module.reset_for_testing()
    bridge_module.reset_for_testing()


def _make_panel(
    qtbot,
    monkeypatch,
    *,
    shape=(4, 2, 8, 8),
    axes=("Z", "C", "Y", "X"),
    voxel=(2.0, 0.5, 0.5),
    channel_names=("DAPI", "RFP"),
    path="sample.nd2",
):
    viewer = ViewerModel()
    data = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(data, axes, voxel=voxel, channel_names=channel_names),
    )
    widget = ND2ReaderWidget(PublicOnlyProxy(viewer))
    qtbot.addWidget(widget)
    said: list[str] = []
    widget._notify = said.append
    if path:
        widget.set_path(path)
    return widget, viewer, said


class TestInPlaceReloadPreservesDisplayAndUpdatesUnits:
    """In-place reload keeps recorded display metadata and applies units/refit/slider restore."""

    def test_adding_channel_with_memory_switch_demotes_previous_base(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _make_panel(qtbot, monkeypatch)
        widget._channel_checkboxes[0].setChecked(True)
        widget._channel_checkboxes[1].setChecked(False)
        widget._memory_eager_radio.setChecked(True)
        widget._update_button.click()

        assert len(viewer.layers) == 1
        assert str(viewer.layers[0].blending) == BASE_BLENDING
        assert viewer.layers[0].metadata[METADATA_KEY]["blending"] == BASE_BLENDING

        # Add RFP below DAPI and switch Memory to Lazy in one Update.
        widget._channel_checkboxes[1].setChecked(True)
        widget._memory_lazy_radio.setChecked(True)
        widget._update_button.click()

        by_name = {layer.name: layer for layer in viewer.layers}
        rfp = next(v for k, v in by_name.items() if "RFP" in k)
        dapi = next(v for k, v in by_name.items() if "DAPI" in k)
        assert str(rfp.blending) == BASE_BLENDING
        assert rfp.metadata[METADATA_KEY]["blending"] == BASE_BLENDING
        assert str(dapi.blending) == STACK_BLENDING
        assert dapi.metadata[METADATA_KEY]["blending"] == STACK_BLENDING

    def test_hiding_base_reloading_and_unhiding_restores_base(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _make_panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        widget._update_button.click()

        rfp = viewer.layers[0]
        dapi = viewer.layers[1]
        assert str(rfp.blending) == BASE_BLENDING
        assert str(dapi.blending) == STACK_BLENDING

        # Hide base -> DAPI becomes base, hidden RFP becomes additive.
        rfp.visible = False
        assert str(dapi.blending) == BASE_BLENDING
        assert str(rfp.blending) == STACK_BLENDING

        # Reload in place (Eager -> Lazy) while RFP is hidden.
        widget._memory_lazy_radio.setChecked(True)
        widget._update_button.click()
        assert rfp.metadata[METADATA_KEY]["blending"] == STACK_BLENDING
        assert dapi.metadata[METADATA_KEY]["blending"] == BASE_BLENDING

        # Unhide RFP -> base hands back cleanly.
        rfp.visible = True
        assert str(rfp.blending) == BASE_BLENDING
        assert str(dapi.blending) == STACK_BLENDING
        assert display_module.base_sentence(viewer) == ""

    def test_hand_set_blending_survives_in_place_reload(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _make_panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        widget._update_button.click()

        dapi = viewer.layers[1]
        dapi.blending = "minimum"
        widget._memory_lazy_radio.setChecked(True)
        widget._update_button.click()

        assert str(dapi.blending) == "minimum"
        viewer.layers[0].visible = False
        viewer.layers[0].visible = True
        assert str(dapi.blending) == "minimum", "hand-set blending stays user-owned after reload"

    def test_combined_memory_and_units_switch_syncs_units_and_refits_even_with_foreign_selected(
        self, qtbot, monkeypatch
    ) -> None:
        widget, viewer, _said = _make_panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        widget._units_pixels_radio.setChecked(True)
        widget._update_button.click()

        # Select a foreign Labels layer so the state-line refresh hits its foreign branch.
        labels = viewer.add_labels(np.zeros((4, 8, 8), dtype=np.uint8), name="mask")
        viewer.layers.selection.active = labels
        viewer.dims.current_step = (2, 0, 0)

        refits = [0]
        monkeypatch.setattr(widget, "_refit_view_keeping_angles", lambda: refits.__setitem__(0, refits[0] + 1))

        widget._memory_lazy_radio.setChecked(True)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        assert refits[0] == 1
        assert next(iter(viewer.dims.current_step)) == 2
        for layer in viewer.layers:
            if layer is labels:
                continue
            assert tuple(float(v) for v in layer.scale) == pytest.approx((2.0, 0.5, 0.5))
            assert tuple(str(u) for u in layer.units) == ("micrometer", "micrometer", "micrometer")


class TestPerFileControlsAndEmptyPanelIntent:
    """Memory and Resize reset for new files; an empty panel keeps ticked radios on Open."""

    def test_browse_and_open_after_another_file_reset_memory_and_resize(self, qtbot, monkeypatch, tmp_path) -> None:
        file_a = tmp_path / "a.nd2"
        file_b = tmp_path / "b.nd2"
        file_c = tmp_path / "c.nd2"
        for f in (file_a, file_b, file_c):
            f.write_bytes(b"ND2")

        widget, viewer, _said = _make_panel(qtbot, monkeypatch, path=str(file_a))
        widget._memory_lazy_radio.setChecked(True)
        widget._resample_box.set_expanded(True)
        widget._resample_iso_radio.setChecked(True)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        # Browse to file B -> per-file controls reset to defaults.
        widget.set_path(str(file_b))
        assert widget._memory_auto_radio.isChecked()
        assert widget._resample_off_radio.isChecked()
        assert not widget._resample_box.is_expanded()
        assert widget._units_pixels_radio.isChecked()

        # Dirty file B's controls, then Open file C -> file C loads with clean defaults.
        widget._memory_eager_radio.setChecked(True)
        widget._resample_box.set_expanded(True)
        widget._resample_iso_radio.setChecked(True)
        widget._units_physical_radio.setChecked(True)
        widget._file_edit.setText(str(file_c))
        widget._open_typed_path()

        assert widget._memory_auto_radio.isChecked()
        assert widget._resample_off_radio.isChecked()
        assert not widget._resample_box.is_expanded()
        assert widget._units_pixels_radio.isChecked()
        assert widget._target_z_spin.value() == 4, "Open must seed manual Z from native shape, not stale isotropic"
        c_layers = [layer for layer in viewer.layers if layer.name.startswith("c_")]
        assert c_layers and all(tuple(float(v) for v in layer.scale) == (1.0, 1.0, 1.0) for layer in c_layers)
        assert all(tuple(layer.data.shape) == (4, 8, 8) for layer in c_layers)

    def test_prefill_resets_memory_and_resize_to_match_drop(self, qtbot, monkeypatch) -> None:
        widget, _viewer, _said = _make_panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        widget._resample_box.set_expanded(True)
        widget._resample_iso_radio.setChecked(True)
        widget._units_physical_radio.setChecked(True)

        widget.prefill(
            {
                "path": "/tmp/dropped.nd2",
                "sizes": {"C": 2, "Z": 4, "Y": 8, "X": 8},
                "dtype": "uint16",
                "axes": ["C", "Z", "Y", "X"],
                "voxel_um": {"Z": 2.0, "Y": 0.5, "X": 0.5},
                "channel_names": ["DAPI", "RFP"],
                "position_names": [],
                "loaded_channels": [0, 1],
            }
        )
        assert widget._memory_auto_radio.isChecked()
        assert widget._resample_off_radio.isChecked()
        assert not widget._resample_box.is_expanded()
        assert widget._units_pixels_radio.isChecked()
        assert widget._target_z_spin.value() == 4, "prefill must seed manual Z from native shape, not stale isotropic"

    def test_removing_last_file_row_resets_per_file_controls_before_next_open(
        self, qtbot, monkeypatch, tmp_path
    ) -> None:
        file_a = tmp_path / "a_close.nd2"
        file_b = tmp_path / "b_close.nd2"
        file_c = tmp_path / "c_close.nd2"
        for f in (file_a, file_b, file_c):
            f.write_bytes(b"ND2")

        widget, viewer, _said = _make_panel(qtbot, monkeypatch, path=str(file_a))
        widget._memory_eager_radio.setChecked(True)
        widget._resample_box.set_expanded(True)
        widget._resample_iso_radio.setChecked(True)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        # Remove the sole file row (confirm removing layers is bypassed by clearing layers first).
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        entry_a = files_module.for_viewer(viewer).entries()[0]
        widget._forget_entry(entry_a)

        assert widget._memory_auto_radio.isChecked()
        assert widget._resample_off_radio.isChecked()
        assert not widget._resample_box.is_expanded()
        assert widget._units_pixels_radio.isChecked()

        # Opening File B after closing File A uses clean session defaults (no carry-over).
        widget._file_edit.setText(str(file_b))
        widget._open_typed_path()
        b_layers = [layer for layer in viewer.layers if layer.name.startswith("b_close_")]
        assert b_layers and all(tuple(layer.data.shape) == (4, 8, 8) for layer in b_layers)
        assert all(tuple(float(v) for v in layer.scale) == (1.0, 1.0, 1.0) for layer in b_layers)

        # Removing File B and THEN explicitly ticking Calibrated on the empty panel keeps that intent.
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        entry_b = files_module.for_viewer(viewer).entries()[0]
        widget._forget_entry(entry_b)
        widget._units_physical_radio.setChecked(True)
        widget._file_edit.setText(str(file_c))
        widget._open_typed_path()
        c_layers = [layer for layer in viewer.layers if layer.name.startswith("c_close_")]
        assert c_layers and all(
            tuple(float(v) for v in layer.scale) == pytest.approx((2.0, 0.5, 0.5)) for layer in c_layers
        )

    def test_mid_replace_failure_rolls_back_scale_units_metadata_registry_and_slider(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _make_panel(qtbot, monkeypatch)
        widget._memory_eager_radio.setChecked(True)
        widget._update_button.click()

        viewer.dims.set_point(0, 2.0)
        step_before = tuple(viewer.dims.current_step)
        ch0, ch1 = list(viewer.layers)
        orig_data = (ch0.data, ch1.data)
        orig_scale = (tuple(float(v) for v in ch0.scale), tuple(float(v) for v in ch1.scale))
        orig_meta = (dict(ch0.metadata), dict(ch1.metadata))

        orig_stamp = widget._stamp_layer
        calls = [0]

        def fail_on_second(layer, spec, load_id, coordinate_mode, *, preserve_display=False):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("injected mid-replace failure")
            return orig_stamp(layer, spec, load_id, coordinate_mode, preserve_display=preserve_display)

        monkeypatch.setattr(widget, "_stamp_layer", fail_on_second)
        widget._memory_lazy_radio.setChecked(True)
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()

        assert ch0.data is orig_data[0] and ch1.data is orig_data[1]
        assert tuple(float(v) for v in ch0.scale) == orig_scale[0]
        assert tuple(float(v) for v in ch1.scale) == orig_scale[1]
        assert ch0.metadata[METADATA_KEY]["coordinate_mode"] == orig_meta[0][METADATA_KEY]["coordinate_mode"]
        assert ch1.metadata[METADATA_KEY]["coordinate_mode"] == orig_meta[1][METADATA_KEY]["coordinate_mode"]
        assert not registry.data_replaced(viewer, ch0)
        assert not registry.data_replaced(viewer, ch1)
        assert tuple(viewer.dims.current_step) == step_before

    def test_open_on_empty_panel_preserves_user_ticked_radios(self, qtbot, monkeypatch, tmp_path) -> None:
        file_a = tmp_path / "empty_open.nd2"
        file_a.write_bytes(b"ND2")
        widget, viewer, _said = _make_panel(qtbot, monkeypatch, path="")

        widget._units_physical_radio.setChecked(True)
        widget._memory_lazy_radio.setChecked(True)
        widget._file_edit.setText(str(file_a))
        widget._open_typed_path()

        assert widget._units_physical_radio.isChecked()
        assert widget._memory_lazy_radio.isChecked()
        assert len(viewer.layers) == 2
        assert all(tuple(float(v) for v in layer.scale) == pytest.approx((2.0, 0.5, 0.5)) for layer in viewer.layers)


class TestHeldBackRefusalLeavesSessionDefaultAlone:
    """Per-file held-back refusal snaps only the radio and row, never the session default."""

    @pytest.mark.parametrize("default_physical", [False, True], ids=["default-px", "default-um"])
    def test_held_back_units_refusal_preserves_session_default(self, qtbot, monkeypatch, default_physical) -> None:
        widget, viewer, _said = _make_panel(qtbot, monkeypatch, shape=(4, 3, 8, 8), channel_names=("C0", "C1", "C2"))
        widget._settings.use_physical_scale = default_physical
        widget._units_pixels_radio.setChecked(True)
        widget._update_button.click()

        ch0 = next(layer for layer in viewer.layers if layer.metadata[METADATA_KEY]["channel_index"] == 0)
        ch0.data = np.zeros_like(ch0.data)

        widget._units_physical_radio.setChecked(True)
        widget._channel_checkboxes[2].setChecked(False)
        assert widget._update_button.isEnabled()
        widget._update_button.click()

        assert widget._units_pixels_radio.isChecked()
        assert widget._settings.use_physical_scale is default_physical


class TestGalleryStrideRestorationRefitAndSentences:
    """Gallery stride recovery, Load/Update-only refit, and truthful state sentences."""

    def test_gallery_stride_reapplies_after_transient_foreign_layer_unless_user_configured(
        self, qtbot, monkeypatch
    ) -> None:
        widget, viewer, _said = _make_panel(
            qtbot,
            monkeypatch,
            shape=(2, 4, 2, 8, 8),
            axes=("P", "Z", "C", "Y", "X"),
        )
        for box in widget._position_checkboxes:
            box.setChecked(True)
        widget._update_button.click()
        grid = display_module._grid(viewer)
        assert grid.enabled is True
        assert grid.stride == -2

        # Turn gallery off by hand -> draw Labels -> remove Labels.
        grid.enabled = False
        assert display_module.gallery_owner(viewer) == "user"
        labels = viewer.add_labels(np.zeros((4, 8, 8), dtype=np.uint8), name="mask")
        assert grid.stride == 1
        viewer.layers.remove(labels)
        assert grid.enabled is False, "must stay off until user presses grid button"
        assert grid.stride == -2, "gallery stride re-applied while off"
        grid.enabled = True
        assert grid.stride == -2
        assert display_module.gallery_owner(viewer) == "plugin"

        # Negative control: user configures stride while Labels is present -> never overwritten.
        grid.enabled = False
        labels2 = viewer.add_labels(np.zeros((4, 8, 8), dtype=np.uint8), name="mask2")
        grid.stride = 4
        viewer.layers.remove(labels2)
        assert grid.stride == 4
        assert display_module.gallery_owner(viewer) == "user"

        # Negative control 2: a subsequent Update while the user-configured grid is off must not hijack it.
        widget._units_physical_radio.setChecked(True)
        widget._update_button.click()
        assert grid.enabled is False
        assert grid.stride == 4
        assert display_module.gallery_owner(viewer) == "user"

    def test_gallery_sentences_never_tell_user_to_press_update(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _make_panel(
            qtbot,
            monkeypatch,
            shape=(2, 4, 2, 8, 8),
            axes=("P", "Z", "C", "Y", "X"),
        )
        for box in widget._position_checkboxes:
            box.setChecked(True)
        widget._update_button.click()

        grid = display_module._grid(viewer)
        grid.enabled = False
        s_off = display_module.gallery_sentence(viewer)
        assert "press Update" not in s_off and "Load or Update" not in s_off
        assert "grid button" in s_off

        labels = viewer.add_labels(np.zeros((4, 8, 8), dtype=np.uint8), name="mask")
        s_foreign = display_module.gallery_sentence(viewer)
        assert "press Update" not in s_foreign

        grid.enabled = True
        s_user = display_module.gallery_sentence(viewer)
        assert "press Update" not in s_user
        grid.enabled = False
        viewer.layers.remove(labels)

    def test_gallery_refits_on_load_and_update_but_never_on_grid_button(self, qtbot, monkeypatch) -> None:
        widget, viewer, _said = _make_panel(
            qtbot,
            monkeypatch,
            shape=(4, 4, 2, 8, 8),
            axes=("P", "Z", "C", "Y", "X"),
        )
        refits = [0]
        monkeypatch.setattr(widget, "_refit_view_keeping_angles", lambda: refits.__setitem__(0, refits[0] + 1))

        # 1 position: no gallery, no refit.
        widget._update_button.click()
        assert refits[0] == 0

        # Update 1 -> 2 positions: gallery turns on -> refit.
        widget._position_checkboxes[1].setChecked(True)
        widget._update_button.click()
        assert refits[0] == 1

        # Update 2 -> 4 positions: tiling changes -> refit.
        widget._position_checkboxes[2].setChecked(True)
        widget._position_checkboxes[3].setChecked(True)
        widget._update_button.click()
        assert refits[0] == 2

        # Grid button toggled by user -> never refits.
        grid = display_module._grid(viewer)
        grid.enabled = False
        grid.enabled = True
        assert refits[0] == 2

        # Update back to 1 position -> gallery turns off -> refit.
        for idx in (1, 2, 3):
            widget._position_checkboxes[idx].setChecked(False)
        widget._update_button.click()
        assert refits[0] == 3

        # Fresh Load directly with 2 positions -> refit.
        for layer in list(viewer.layers):
            viewer.layers.remove(layer)
        widget._position_checkboxes[1].setChecked(True)
        widget._load_into_napari()
        assert refits[0] == 4


class TestSliderClampingAcrossAllThreeDoors:
    """All three slider-clamping entry points (drop, Load, Update) move only out-of-range axes."""

    def test_load_door_clamps_out_of_range_slider_and_updates_state_label(self, qtbot, monkeypatch) -> None:
        viewer = ViewerModel()
        viewer.add_image(np.zeros((11, 8, 8), dtype=np.uint16), name="tall", axis_labels=("Z", "Y", "X"))
        viewer.dims.set_point(0, 8.0)

        short = np.zeros((3, 2, 8, 8), dtype=np.uint16)
        patch_nd2_file(monkeypatch, widget_module, make_nd2_class(short, ("Z", "C", "Y", "X")))
        widget = ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path("short_load.nd2")
        widget._load_into_napari()

        assert viewer.dims.current_step[0] == 1
        assert "short_load.nd2" in display_module.slider_sentence(viewer)
        assert "short_load.nd2" in widget._layer_state_label.text()

    @pytest.mark.xfail(sys.platform == "win32", reason="panel text elides more on Windows fonts (0.1.1)", strict=False)
    def test_update_door_clamps_out_of_range_slider_and_updates_state_label(self, qtbot, monkeypatch) -> None:
        viewer = ViewerModel()
        viewer.add_image(np.zeros((11, 8, 8), dtype=np.uint16), name="tall", axis_labels=("Z", "Y", "X"))

        short = np.zeros((3, 2, 8, 8), dtype=np.uint16)
        patch_nd2_file(monkeypatch, widget_module, make_nd2_class(short, ("Z", "C", "Y", "X")))
        widget = ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path("short_update.nd2")
        widget._channel_checkboxes[0].setChecked(True)
        widget._channel_checkboxes[1].setChecked(False)
        widget._update_button.click()

        # Move Z slider back out of range of the short stack, then add channel 1 via Update.
        viewer.dims.set_point(0, 9.0)
        widget._channel_checkboxes[1].setChecked(True)
        widget._update_button.click()

        assert viewer.dims.current_step[0] == 1
        assert "short_update.nd2" in display_module.slider_sentence(viewer)
        assert "short_update.nd2" in widget._layer_state_label.text()

    def test_drop_door_seal_clamps_out_of_range_slider_and_clears_when_empty(
        self, qtbot, monkeypatch, tmp_path
    ) -> None:
        viewer = ViewerModel()
        viewer.add_image(np.zeros((11, 8, 8), dtype=np.uint16), name="tall", axis_labels=("Z", "Y", "X"))
        viewer.dims.set_point(0, 9.0)
        widget = ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)

        short_path = tmp_path / "short_drop.nd2"
        short_path.write_bytes(b"ND2")
        short = np.zeros((3, 2, 8, 8), dtype=np.uint16)
        fake_cls = make_nd2_class(short, ("Z", "C", "Y", "X"))
        monkeypatch.setattr(nd2, "ND2File", fake_cls)

        def _capture():
            bridge_module._watch(viewer)
            return viewer

        monkeypatch.setattr(bridge_module, "capture_viewer", _capture)
        monkeypatch.setattr(bridge_module, "_schedule_open", lambda *_a, **_k: None)
        monkeypatch.setattr(bridge_module, "arm_timeout", lambda *_a, **_k: None)

        reader = reader_module.get_reader(str(short_path))
        assert reader is not None
        tuples = reader(str(short_path))
        for data, meta, _kind in tuples:
            viewer.add_image(data, **meta)

        assert viewer.dims.current_step[0] == 1
        assert "short_drop.nd2" in display_module.slider_sentence(viewer)
        assert "short_drop.nd2" in widget._layer_state_label.text()
        assert registry.groups(viewer)

        # Foreign selection still shows both slider_sentence and base_sentence.
        short_base = next(layer for layer in viewer.layers if registry.owns(viewer, layer))
        short_base.blending = STACK_BLENDING
        mask = viewer.add_labels(np.zeros((3, 8, 8), dtype=np.uint8), name="mask")
        viewer.layers.selection.active = mask
        state_text = widget._layer_state_label.text()
        assert "no opaque base" in state_text
        assert "short_drop.nd2" in state_text

        # Removing all plugin layers clears the slider sentence.
        for layer in list(viewer.layers):
            if registry.owns(viewer, layer):
                viewer.layers.remove(layer)
        display_module.refresh(viewer)
        assert display_module.slider_sentence(viewer) == ""

    def test_displayed_axis_is_never_clamped_in_3d(self) -> None:
        viewer = ViewerModel()
        viewer.add_image(np.zeros((6, 11, 8, 8), dtype=np.uint16), name="tall", axis_labels=("T", "Z", "Y", "X"))
        viewer.dims.ndisplay = 3  # Z, Y, X displayed; only T is a slider.
        viewer.dims.set_point(0, 5.0)
        viewer.dims.set_point(1, 9.0)
        short = viewer.add_image(
            np.zeros((2, 3, 8, 8), dtype=np.uint16),
            name="short",
            axis_labels=("T", "Z", "Y", "X"),
        )
        moved = display_module.clamp_sliders_for_new_layers(viewer, [short])
        assert [ax for ax, _ in moved] == ["T"]
        assert viewer.dims.point[1] == pytest.approx(9.0), "displayed Z axis must stay untouched"
