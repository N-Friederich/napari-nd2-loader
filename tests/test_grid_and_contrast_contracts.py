"""Regression tests for grid ownership, contrast slider range, shared contrast, and panel contracts."""

from __future__ import annotations

import time
import types
from pathlib import Path

import nd2
import numpy as np
import pytest
import dask.array as da
from napari.qt import get_stylesheet
from qtpy.QtCore import Qt
from napari.components import ViewerModel
from napari.utils._proxies import PublicOnlyProxy

import napari_nd2_loader._core as core
import napari_nd2_loader._files as files
import napari_nd2_loader._reader as reader
import napari_nd2_loader._widget as widget_mod
import napari_nd2_loader._display as display
import napari_nd2_loader._settings as settings
from napari_nd2_loader._registry import METADATA_KEY

from ._fakes import FakeViewer, patch_nd2_file


def _make_nd2_cls(
    data: np.ndarray,
    axes: tuple[str, ...],
    *,
    position_names: tuple[str | None, ...] = (),
    channel_specs: tuple[dict, ...] = (),
    text_info: dict[str, str] | None = None,
    raw_d_objective_mag: float | None = None,
    raw_meta_present: bool = True,
    is_legacy: bool = False,
    is_rgb: bool = False,
    voxel: tuple[float, float, float] = (1.0, 0.2, 0.2),
    block_counter: list[tuple[int, ...]] | None = None,
    fail_on_block: Exception | None = None,
):
    from nd2.structures import Position, XYPosLoop, StagePosition, XYPosLoopParams

    xy_loops = []
    if position_names:
        xy_loops.append(
            XYPosLoop(
                count=len(position_names),
                nestingLevel=0,
                parameters=XYPosLoopParams(
                    isSettingZ=False,
                    points=[
                        Position(stagePositionUm=StagePosition(float(i * 10), 0.0, 0.0), name=name)
                        for i, name in enumerate(position_names)
                    ],
                ),
            )
        )

    channels = []
    for idx, spec in enumerate(channel_specs):
        channels.append(
            types.SimpleNamespace(
                channel=types.SimpleNamespace(
                    name=spec.get("name", f"ch{idx}"),
                    emissionLambdaNm=spec.get("emission"),
                    excitationLambdaNm=spec.get("excitation"),
                    color=types.SimpleNamespace(r=0, g=255, b=0),
                ),
                microscope=types.SimpleNamespace(
                    objectiveName=spec.get("objective_name"),
                    objectiveMagnification=spec.get("objective_magnification"),
                    objectiveNumericalAperture=spec.get("numerical_aperture"),
                    immersionRefractiveIndex=spec.get("immersion_refractive_index"),
                    zoomMagnification=spec.get("zoom_magnification"),
                    modalityFlags=list(spec.get("modality", [])),
                ),
                volume=types.SimpleNamespace(axesCalibrated=(True, True, True)),
            )
        )

    vz, vy, vx = voxel

    class _MockND2:
        dtype = data.dtype
        experiment = xy_loops
        attributes = types.SimpleNamespace(bitsPerComponentInMemory=int(data.dtype.itemsize) * 8)
        metadata = types.SimpleNamespace(channels=channels)

        def __init__(self, path, *a, **k):
            self.path = path
            self.sizes = {ax: int(sz) for ax, sz in zip(axes, data.shape, strict=True) if sz != 1}
            self.is_rgb = is_rgb
            self.is_legacy = is_legacy
            self.text_info = dict(text_info or {})

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def voxel_size(self):
            return types.SimpleNamespace(x=vx, y=vy, z=vz)

        def unstructured_metadata(self, strip_prefix: bool = True):
            if not raw_meta_present:
                return {}
            pic: dict = {}
            if raw_d_objective_mag is not None:
                pic["dObjectiveMag"] = raw_d_objective_mag
            return {"ImageMetadataSeqLV|0": {"SLxPictureMetadata": pic}}

        def to_dask(self, wrapper: bool = True, copy: bool = True):
            kept_axes = [ax for ax, sz in zip(axes, data.shape, strict=True) if sz != 1]
            served = data.reshape(tuple(sz for sz in data.shape if sz != 1))
            frame_axes = {"C", "Y", "X", "S"}
            chunks = tuple(
                (sz,) if ax in frame_axes else (1,) * sz for ax, sz in zip(kept_axes, served.shape, strict=True)
            )
            if block_counter is None and fail_on_block is None:
                return da.from_array(served, chunks=chunks)

            def _read_block(block_id=None):
                if fail_on_block is not None:
                    raise fail_on_block
                bid = tuple(int(v) for v in block_id)
                if block_counter is not None:
                    block_counter.append(bid)
                sl = tuple(
                    slice(None) if ax in frame_axes else slice(bid[i], bid[i] + 1) for i, ax in enumerate(kept_axes)
                )
                return served[sl]

            return da.map_blocks(_read_block, chunks=chunks, dtype=served.dtype)

        def asarray(self):
            return data.reshape(tuple(sz for sz in data.shape if sz != 1))

    return _MockND2


def _patch_all(monkeypatch, cls) -> None:
    monkeypatch.setattr(core.nd2, "ND2File", cls)
    monkeypatch.setattr(nd2, "ND2File", cls)
    patch_nd2_file(monkeypatch, widget_mod, cls)


class TestCustomSizeRowSwitchAndReset:
    """Switching rows preserves Custom size with keep_ratio off and resets defaults for new files."""

    def test_row_return_keeps_custom_size_without_keep_ratio_and_resets_interpolation(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr_a = np.arange(10 * 2 * 16 * 16, dtype=np.uint16).reshape(10, 2, 16, 16)
        arr_b = np.arange(6 * 2 * 12 * 12, dtype=np.uint16).reshape(6, 2, 12, 12)
        cls_a = _make_nd2_cls(
            arr_a,
            ("Z", "C", "Y", "X"),
            channel_specs=({"name": "DAPI", "emission": 450.0}, {"name": "GFP", "emission": 520.0}),
        )
        cls_b = _make_nd2_cls(
            arr_b,
            ("Z", "C", "Y", "X"),
            channel_specs=({"name": "Cy5", "emission": 670.0}, {"name": "RFP", "emission": 600.0}),
        )
        p_a = tmp_path / "a.nd2"
        p_b = tmp_path / "b.nd2"
        p_a.write_bytes(b"ND2A")
        p_b.write_bytes(b"ND2B")

        def _dispatch(path, *a, **k):
            return cls_a(path, *a, **k) if Path(path).name == "a.nd2" else cls_b(path, *a, **k)

        _patch_all(monkeypatch, _dispatch)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p_a))
        widget._channel_checkboxes[1].setChecked(False)
        widget._memory_eager_radio.setChecked(True)
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(False)
        widget._interp_combo.setCurrentText("Nearest")
        widget._target_z_spin.setValue(21)
        widget._target_y_spin.setValue(12)
        widget._target_x_spin.setValue(14)
        widget._load_into_napari()
        assert tuple(viewer.layers[0].data.shape) == (21, 12, 14)

        # Opening another file resets per-file controls including keep_ratio and interpolation.
        widget.set_path(str(p_b))
        assert widget._keep_ratio_checkbox.isChecked() is True
        assert widget._interp_combo.currentText() == "Linear"
        assert widget._resample_off_radio.isChecked() is True
        widget._load_into_napari()

        # Returning to file A's row keeps its custom targets and offers no phantom reload.
        entry_a = next(e for e in widget._file_list() if Path(e.path).name == "a.nd2")
        widget._show_entry(entry_a)
        assert (
            widget._target_z_spin.value(),
            widget._target_y_spin.value(),
            widget._target_x_spin.value(),
        ) == (21, 12, 14)
        assert widget._keep_ratio_checkbox.isChecked() is False
        assert widget._interp_combo.currentText() == "Nearest"
        assert widget._update_button.isEnabled() is False

        # Ticking the second channel adds it at the same custom size without rebuilding ch0.
        ch0_layer = next(ly for ly in viewer.layers if ly.metadata[METADATA_KEY]["source_path"] == str(p_a))
        ch0_data_id = id(ch0_layer.data)
        widget._channel_checkboxes[1].setChecked(True)
        widget._update_into_napari()
        a_layers = [ly for ly in viewer.layers if ly.metadata[METADATA_KEY]["source_path"] == str(p_a)]
        assert len(a_layers) == 2
        assert all(tuple(ly.data.shape) == (21, 12, 14) for ly in a_layers)
        assert id(ch0_layer.data) == ch0_data_id


class TestGridOwnershipAndRelease:
    """User grid edits emit a one-time notice, never get overridden, and release on grid-off."""

    def test_stride_edit_while_off_announces_once_and_returns_ownership_after_grid_off(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr = np.arange(2 * 2 * 16 * 16, dtype=np.uint16).reshape(2, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("P", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "grid.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        display.watch(viewer)

        grid = display._grid(viewer)
        # User edits stride before loading, even returning it to 1.
        grid.stride = 2
        grid.stride = 1
        assert grid.enabled is False

        widget.set_path(str(p))
        for cb in widget._position_checkboxes:
            cb.setChecked(True)
        widget._load_into_napari()

        assert grid.enabled is False
        assert display.gallery_owner(viewer) == "user"
        assert display.gallery_tiling(viewer) == (False, None, 0)
        first_notice = display.gallery_sentence(viewer)
        assert "yours" in first_notice.lower()
        assert "press Update" not in first_notice and "Load or Update" not in first_notice

        # Even while user turns their own grid ON, it does not count as plugin tiling.
        grid.enabled = True
        assert display.gallery_tiling(viewer) == (False, None, 0)
        grid.enabled = False
        # Re-edit stride so ownership stays user for the dismissal check below.
        grid.stride = 2
        display.refresh(viewer)
        # Next Update dismisses the one-time notice while keeping grid ownership with the user.
        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()
        assert grid.enabled is False
        assert display.gallery_sentence(viewer) == ""

        # Turning grid on and off returns ownership to the plugin on the next Update.
        grid.enabled = True
        grid.enabled = False
        widget._units_pixels_radio.setChecked(True)
        widget._update_into_napari()
        assert grid.enabled is True
        assert grid.stride == -2
        assert display.gallery_owner(viewer) == "plugin"

    def test_hand_edited_shape_never_promises_clean_gallery_and_reclaims_auto_shape_after_off(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr = np.arange(4 * 2 * 16 * 16, dtype=np.uint16).reshape(4, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("P", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "shape.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        widget._load_into_napari()

        grid = display._grid(viewer)
        grid.shape = (1, 2)
        for cb in widget._position_checkboxes:
            cb.setChecked(True)
        widget._update_into_napari()

        assert grid.enabled is False
        sentence = display.gallery_sentence(viewer)
        assert "Press napari's grid button to show the positions side by side again" not in sentence
        assert "yours" in sentence.lower()

        # Turn grid on and off -> next Update reclaims ownership and resets fixed shape to auto.
        grid.enabled = True
        grid.enabled = False
        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()
        assert grid.enabled is True
        assert grid.stride == -2
        assert tuple(grid.shape) == (-1, -1)

        # Adding and removing a foreign layer must not resurrect the abandoned (1, 2) shape.
        mask = viewer.add_labels(np.zeros((16, 16), dtype=np.uint8), name="mask")
        assert tuple(grid.shape) == (-1, -1)
        viewer.layers.remove(mask)
        assert grid.enabled is True
        assert grid.stride == -2
        assert tuple(grid.shape) == (-1, -1)

    @pytest.mark.parametrize("remove_while_on", [False, True])
    def test_grid_toggle_during_foreign_layer_preserves_gallery_stride_recovery(
        self, qtbot, monkeypatch, tmp_path: Path, remove_while_on: bool
    ) -> None:
        arr = np.arange(2 * 2 * 16 * 16, dtype=np.uint16).reshape(2, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("P", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "foreign.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        for cb in widget._position_checkboxes:
            cb.setChecked(True)
        widget._load_into_napari()
        grid = display._grid(viewer)
        assert grid.enabled is True and grid.stride == -2

        labels = viewer.add_labels(np.zeros((16, 16), dtype=np.uint8), name="mask")
        assert grid.enabled is False and grid.stride == 1

        grid.enabled = True
        if remove_while_on:
            viewer.layers.remove(labels)
            grid.enabled = False
        else:
            grid.enabled = False
            viewer.layers.remove(labels)

        assert grid.enabled is False
        assert grid.stride == -2
        grid.enabled = True
        assert grid.stride == -2
        assert display.gallery_owner(viewer) == "plugin"

    def test_deferred_grid_echo_matching_intended_state_never_steals_ownership(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr = np.arange(2 * 2 * 16 * 16, dtype=np.uint16).reshape(2, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("P", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "echo.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        for cb in widget._position_checkboxes:
            cb.setChecked(True)
        widget._load_into_napari()
        assert display.gallery_owner(viewer) == "plugin"

        # Simulate a deferred Qt echo re-emitting the exact state the plugin wrote.
        grid = display._grid(viewer)
        grid.events.stride()
        grid.events.shape()
        grid.events.enabled()
        assert display.gallery_owner(viewer) == "plugin"
        assert display._states[viewer].disabled is False


class TestBaseNoticeRollbackAndPanelEdges:
    """Tile/visibility-aware base notice, rollback slider restoration, and panel state hygiene."""

    def test_base_notice_ignores_other_tile_and_hidden_layers_below(self, qtbot, monkeypatch, tmp_path: Path) -> None:
        arr = np.arange(2 * 2 * 16 * 16, dtype=np.uint16).reshape(2, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("P", "C", "Y", "X"),
            position_names=("A1", "A2"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "base.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        for cb in widget._position_checkboxes:
            cb.setChecked(True)
        widget._load_into_napari()

        pos0_layers = [ly for ly in viewer.layers if ly.metadata[METADATA_KEY]["position_index"] == 0]
        pos1_layers = [ly for ly in viewer.layers if ly.metadata[METADATA_KEY]["position_index"] == 1]

        # In gallery mode, pos1 is in a separate tile -> no warning.
        pos0_layers[0].blending = "additive"
        display.refresh(viewer)
        assert display.base_sentence(viewer) == ""

        # Grid off, but pos1 hidden -> still no visible layer below pos0.
        display._grid(viewer).enabled = False
        for ly in pos1_layers:
            ly.visible = False
        display.refresh(viewer)
        assert display.base_sentence(viewer) == ""

        # Unhide pos1 -> now pos0 sits directly above a visible layer.
        pos1_layers[0].visible = True
        display.refresh(viewer)
        assert "pos0 \u00b7 A1" in display.base_sentence(viewer)

    def test_rolled_back_update_restores_slider_after_removing_added_layers(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr = np.arange(3 * 2 * 16 * 16, dtype=np.uint16).reshape(3, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("Z", "C", "Y", "X"),
            voxel=(2.0, 0.5, 0.5),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "rb.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        widget._channel_checkboxes[1].setChecked(False)
        widget._load_into_napari()
        viewer.dims.set_current_step(0, 2)
        assert viewer.dims.current_step[0] == 2

        # Add ch1 + Isotropic (which expands Z from 3 to 12 and would shift dims.nsteps),
        # then fail during the replace phase on ch0.
        widget._channel_checkboxes[1].setChecked(True)
        widget._resample_iso_radio.setChecked(True)
        real_stamp = widget._stamp_layer

        def _boom_on_preserve(layer, spec, load_id, coord, *, preserve_display=False):
            if preserve_display:
                raise RuntimeError("injected replace failure")
            return real_stamp(layer, spec, load_id, coord, preserve_display=preserve_display)

        monkeypatch.setattr(widget, "_stamp_layer", _boom_on_preserve)
        widget._update_into_napari()

        assert len(viewer.layers) == 1
        assert viewer.dims.current_step[0] == 2

    @pytest.mark.parametrize("initial_default", [False, True])
    def test_refused_pixels_update_leaves_session_default_untouched(
        self, qtbot, monkeypatch, tmp_path: Path, initial_default: bool
    ) -> None:
        arr = np.arange(3 * 2 * 16 * 16, dtype=np.uint16).reshape(3, 2, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("Z", "C", "Y", "X"),
            voxel=(2.0, 0.5, 0.5),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
        )
        p = tmp_path / "units_refused.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        settings.set_use_physical_scale(initial_default, viewer)
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        widget._units_physical_radio.setChecked(True)
        widget._load_into_napari()

        # User takes over one layer's array, then tries to switch the group back to Pixels.
        viewer.layers[0].data = np.ones((3, 16, 16), dtype=np.uint16)
        widget._units_pixels_radio.setChecked(True)
        widget._update_into_napari()

        assert widget._units_physical_radio.isChecked() is True
        assert settings.use_physical_scale(viewer) is initial_default

    def test_failed_browse_resets_memory_and_resize_state(self, qtbot, monkeypatch, tmp_path: Path) -> None:
        arr = np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16)
        cls = _make_nd2_cls(arr, ("Z", "Y", "X"), channel_specs=({"name": "GFP"},))
        good = tmp_path / "good.nd2"
        good.write_bytes(b"ND2")
        bad = tmp_path / "bad.nd2"
        bad.write_bytes(b"CORRUPT")

        def _dispatch(path, *a, **k):
            if Path(path).name == "bad.nd2":
                raise RuntimeError("broken header")
            return cls(path, *a, **k)

        _patch_all(monkeypatch, _dispatch)

        viewer = FakeViewer()
        widget = widget_mod.ND2ReaderWidget(viewer)
        qtbot.addWidget(widget)
        widget.set_path(str(good))
        widget._memory_lazy_radio.setChecked(True)
        assert widget._resample_box.isEnabled() is False

        widget.set_path(str(bad))
        assert widget._memory_auto_radio.isChecked() is True
        assert widget._resample_box.isEnabled() is True
        assert widget._resample_box.toolTip() == ""

    def test_open_same_unloaded_path_preserves_panel_choices(self, qtbot, monkeypatch, tmp_path: Path) -> None:
        arr = np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16)
        cls = _make_nd2_cls(arr, ("Z", "Y", "X"), channel_specs=({"name": "GFP"},))
        p_a = tmp_path / "already_loaded.nd2"
        p_b = tmp_path / "same.nd2"
        p_a.write_bytes(b"ND2A")
        p_b.write_bytes(b"ND2B")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        # Load File A first so FileList has an existing loaded current row.
        widget.set_path(str(p_a))
        widget._load_into_napari()
        assert len(viewer.layers) == 1

        # Now browse File B, choose virtual stack, and press Open on File B -> must stay lazy.
        widget.set_path(str(p_b))
        widget._memory_lazy_radio.setChecked(True)
        widget._open_typed_path()

        assert len(viewer.layers) == 2
        b_layers = [ly for ly in viewer.layers if ly.metadata[METADATA_KEY]["source_path"] == str(p_b)]
        assert len(b_layers) == 1
        assert files.is_lazy(b_layers[0]) is True

    def test_session_physical_default_set_after_dock_open_reaches_first_browsed_file(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr = np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16)
        cls = _make_nd2_cls(arr, ("Z", "Y", "X"), channel_specs=({"name": "GFP"},))
        p = tmp_path / "first.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        settings.set_use_physical_scale(True, viewer)
        widget.set_path(str(p))
        assert widget._units_physical_radio.isChecked() is True


class TestContrastRangeAndSharedPositionLimits:
    """Full dtype contrast_limits_range and pooled/inherited cross-position limits."""

    def test_dtype_contrast_range_covers_integers_bool_and_finite_floats(self) -> None:
        assert core.dtype_contrast_range(np.uint8) == (0.0, 255.0)
        assert core.dtype_contrast_range(np.uint16) == (0.0, 65535.0)
        assert core.dtype_contrast_range(np.int16) == (-32768.0, 32767.0)
        assert core.dtype_contrast_range(np.bool_) == (0.0, 1.0)
        f_lo, f_hi = core.dtype_contrast_range(np.float32, (0.2, 0.8))
        assert np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo <= 0.0 and f_hi >= 1.0
        f2_lo, f2_hi = core.dtype_contrast_range(np.float64, (-5.0, 20.0))
        assert np.isfinite(f2_lo) and np.isfinite(f2_hi) and f2_lo < -5.0 and f2_hi > 20.0

    def test_full_dtype_slider_range_across_drop_load_and_update_with_zero_extra_reads(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(42)
        arr = rng.integers(100, 400, size=(2, 3, 2, 16, 16), dtype=np.uint16)
        reads: list[tuple[int, ...]] = []
        cls = _make_nd2_cls(
            arr,
            ("P", "Z", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
            block_counter=reads,
        )
        p = tmp_path / "range.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        # 1) Real drop-seal path via _files.note_read widens contrast_limits_range with 0 extra reads.
        viewer = ViewerModel()
        tuples = reader.reader_function(str(p))
        added_drop = []
        for data, meta, _kind in tuples:
            ly = viewer.add_image(data, **meta)
            assert tuple(ly.contrast_limits_range) == pytest.approx(tuple(ly.contrast_limits))
            added_drop.append(ly)
        reads.clear()
        load_id = added_drop[0].metadata[METADATA_KEY]["load_id"]
        files.note_read(
            viewer,
            str(p),
            {"sizes": {"P": 2, "Z": 3, "C": 2, "Y": 16, "X": 16}},
            load_id,
            added_drop,
        )
        assert len(reads) == 0
        for ly in added_drop:
            assert tuple(ly.contrast_limits_range) == (0.0, 65535.0)
        # RGB layers are left alone by apply_contrast_limits_range.
        rgb_layer = viewer.add_image(np.zeros((8, 8, 3), dtype=np.uint8), rgb=True, name="rgb")
        rgb_range_before = tuple(rgb_layer.contrast_limits_range)
        core.apply_contrast_limits_range(rgb_layer)
        assert tuple(rgb_layer.contrast_limits_range) == rgb_range_before

        # 2) Widget lazy Load + Update-add (measure pre-insertion reads cleanly)
        viewer2 = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer2))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        widget._memory_lazy_radio.setChecked(True)

        prepare_reads: list[int] = []
        orig_prepare = widget._prepare_selection

        def _counting_prepare(*args, **kwargs):
            before = len(reads)
            out = orig_prepare(*args, **kwargs)
            prepare_reads.append(len(reads) - before)
            return out

        monkeypatch.setattr(widget, "_prepare_selection", _counting_prepare)
        reads.clear()
        widget._load_into_napari()
        assert prepare_reads == [1], f"expected 1 shared sampled frame on Load, got {prepare_reads}"
        for ly in viewer2.layers:
            assert tuple(ly.contrast_limits_range) == (0.0, 65535.0)
            assert ly.contrast_limits[1] < 500.0

        # Adding position 1 copies ch0/ch1 limits (0 extra sampling reads) and sets full range.
        viewer2.layers[0].contrast_limits = (55.0, 999.0)
        viewer2.layers[1].contrast_limits = (77.0, 888.0)
        reads.clear()
        prepare_reads.clear()
        widget._position_checkboxes[1].setChecked(True)
        widget._update_into_napari()
        assert prepare_reads == [0], (
            f"adding a position for already-loaded channels must read 0 frames, got {prepare_reads}"
        )
        by_pair = {
            (ly.metadata[METADATA_KEY]["position_index"], ly.metadata[METADATA_KEY]["channel_index"]): ly
            for ly in viewer2.layers
        }
        assert tuple(by_pair[(1, 0)].contrast_limits) == pytest.approx(tuple(by_pair[(0, 0)].contrast_limits))
        assert tuple(by_pair[(1, 1)].contrast_limits) == pytest.approx(tuple(by_pair[(0, 1)].contrast_limits))
        assert tuple(by_pair[(1, 0)].contrast_limits_range) == (0.0, 65535.0)

    @pytest.mark.parametrize("lazy", [False, True])
    def test_multiposition_load_pools_contrast_per_channel(
        self, qtbot, monkeypatch, tmp_path: Path, lazy: bool
    ) -> None:
        rng = np.random.default_rng(7)
        arr = np.zeros((2, 3, 2, 16, 16), dtype=np.uint16)
        arr[0, :, 0] = rng.integers(50, 150, size=(3, 16, 16), dtype=np.uint16)
        arr[1, :, 0] = rng.integers(500, 2000, size=(3, 16, 16), dtype=np.uint16)
        arr[0, :, 1] = rng.integers(300, 900, size=(3, 16, 16), dtype=np.uint16)
        arr[1, :, 1] = rng.integers(1000, 4000, size=(3, 16, 16), dtype=np.uint16)
        reads: list[tuple[int, ...]] = []
        cls = _make_nd2_cls(
            arr,
            ("P", "Z", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
            block_counter=reads,
        )
        p = tmp_path / "pooled.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        for cb in widget._position_checkboxes:
            cb.setChecked(True)
        if lazy:
            widget._memory_lazy_radio.setChecked(True)
        else:
            widget._memory_eager_radio.setChecked(True)
        prepare_reads: list[int] = []
        orig_prepare = widget._prepare_selection

        def _counting_prepare(*args, **kwargs):
            before = len(reads)
            out = orig_prepare(*args, **kwargs)
            prepare_reads.append(len(reads) - before)
            return out

        monkeypatch.setattr(widget, "_prepare_selection", _counting_prepare)
        widget._load_into_napari()

        by_pair = {
            (ly.metadata[METADATA_KEY]["position_index"], ly.metadata[METADATA_KEY]["channel_index"]): ly
            for ly in viewer.layers
        }
        assert tuple(by_pair[(0, 0)].contrast_limits) == pytest.approx(tuple(by_pair[(1, 0)].contrast_limits))
        assert tuple(by_pair[(0, 1)].contrast_limits) == pytest.approx(tuple(by_pair[(1, 1)].contrast_limits))
        if lazy:
            # 1 shared mid-Z frame read per position across both channels during preparation.
            assert prepare_reads == [2]

    def test_source_changed_error_during_widget_contrast_sampling_notifies_and_aborts(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        arr = np.arange(2 * 3 * 16 * 16, dtype=np.uint16).reshape(2, 3, 16, 16)
        cls = _make_nd2_cls(
            arr,
            ("Z", "C", "Y", "X"),
            channel_specs=({"name": "GFP"}, {"name": "Cy5"}),
            fail_on_block=core.SourceChangedError("sample file changed mid-read"),
        )
        p = tmp_path / "changed.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        said: list[str] = []
        widget._notify = said.append
        widget.set_path(str(p))
        widget._memory_lazy_radio.setChecked(True)
        widget._load_into_napari()

        assert len(viewer.layers) == 0
        assert any("sample file changed mid-read" in msg for msg in said)

    def test_update_mixed_existing_and_new_channel_and_position_swap_and_replace_zero_reads(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(19)
        arr = np.zeros((2, 3, 2, 16, 16), dtype=np.uint16)
        arr[0, :, 0] = rng.integers(50, 200, size=(3, 16, 16), dtype=np.uint16)
        arr[1, :, 0] = rng.integers(400, 1200, size=(3, 16, 16), dtype=np.uint16)
        arr[0, :, 1] = rng.integers(100, 500, size=(3, 16, 16), dtype=np.uint16)
        arr[1, :, 1] = rng.integers(800, 3000, size=(3, 16, 16), dtype=np.uint16)
        reads: list[tuple[int, ...]] = []
        cls = _make_nd2_cls(
            arr,
            ("P", "Z", "C", "Y", "X"),
            channel_specs=({"name": "GFP", "emission": 520.0}, {"name": "Cy5", "emission": 670.0}),
            block_counter=reads,
        )
        p = tmp_path / "mixed_update.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        qtbot.addWidget(widget)
        widget.set_path(str(p))
        widget._channel_checkboxes[1].setChecked(False)
        widget._memory_lazy_radio.setChecked(True)
        widget._load_into_napari()

        # Tune pos0 ch0, then Update adding pos1 AND brand-new ch1 for both positions.
        viewer.layers[0].contrast_limits = (33.0, 777.0)
        widget._position_checkboxes[1].setChecked(True)
        widget._channel_checkboxes[1].setChecked(True)
        widget._update_into_napari()

        by_pair = {
            (ly.metadata[METADATA_KEY]["position_index"], ly.metadata[METADATA_KEY]["channel_index"]): ly
            for ly in viewer.layers
        }
        assert tuple(by_pair[(1, 0)].contrast_limits) == pytest.approx((33.0, 777.0))
        assert tuple(by_pair[(0, 1)].contrast_limits) == pytest.approx(tuple(by_pair[(1, 1)].contrast_limits))

        # In-place replace (Lazy -> Eager -> Lazy) reads 0 contrast sampling frames on Lazy replace.
        widget._memory_eager_radio.setChecked(True)
        widget._update_into_napari()
        prepare_reads: list[int] = []
        orig_prepare = widget._prepare_selection

        def _count_prep(*args, **kwargs):
            before = len(reads)
            out = orig_prepare(*args, **kwargs)
            prepare_reads.append(len(reads) - before)
            return out

        monkeypatch.setattr(widget, "_prepare_selection", _count_prep)
        widget._memory_lazy_radio.setChecked(True)
        widget._update_into_napari()
        assert prepare_reads == [0], f"in-place Lazy replace should read 0 contrast frames, got {prepare_reads}"

        # Replacing pos0 with pos1 (or skipping a data_replaced layer) behaves cleanly.
        by_pair = {
            (ly.metadata[METADATA_KEY]["position_index"], ly.metadata[METADATA_KEY]["channel_index"]): ly
            for ly in viewer.layers
        }
        by_pair[(0, 0)].data = np.ones((3, 16, 16), dtype=np.uint16)
        by_pair[(0, 0)].contrast_limits = (1.0, 2.0)
        by_pair[(1, 0)].contrast_limits = (44.0, 888.0)
        # Untick pos1 then re-add pos1 -> must NOT inherit (1.0, 2.0) from data_replaced pos0.
        widget._position_checkboxes[1].setChecked(False)
        widget._update_into_napari()
        widget._position_checkboxes[1].setChecked(True)
        widget._update_into_napari()
        by_pair2 = {
            (ly.metadata[METADATA_KEY]["position_index"], ly.metadata[METADATA_KEY]["channel_index"]): ly
            for ly in viewer.layers
        }
        assert tuple(by_pair2[(1, 0)].contrast_limits) != pytest.approx((1.0, 2.0))


class TestMagnificationSourceElisionAndPlainText:
    """Magnification provenance, index-preserving elision, binary-search speed, and plain text."""

    @pytest.mark.parametrize(
        ("mag", "raw_mag", "raw_present", "is_legacy", "expected_source"),
        [
            (60.0, 60.0, True, False, "file"),
            (100.0, -1.0, True, False, "objective name"),
            (40.0, None, True, False, "objective name"),
            (20.0, None, False, True, "file"),
            (100.0, None, False, False, None),
            (None, -1.0, True, False, None),
        ],
    )
    def test_magnification_source_provenance(
        self, monkeypatch, tmp_path: Path, mag, raw_mag, raw_present, is_legacy, expected_source
    ) -> None:
        arr = np.arange(16 * 16, dtype=np.uint16).reshape(16, 16)
        cls = _make_nd2_cls(
            arr,
            ("Y", "X"),
            channel_specs=({"name": "GFP", "objective_name": "Plan Apo 100x", "objective_magnification": mag},),
            raw_d_objective_mag=raw_mag,
            raw_meta_present=raw_present,
            is_legacy=is_legacy,
        )
        p = tmp_path / "mag.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        tuples = reader.reader_function(str(p))
        acq = tuples[0][1]["metadata"][METADATA_KEY]["acquisition"]
        assert acq["objective_magnification"] == mag
        assert acq["magnification_source"] == expected_source

    def test_position_elision_always_keeps_zero_based_index_and_plain_text_labels(
        self, qtbot, monkeypatch, tmp_path: Path
    ) -> None:
        names = tuple(f"Plate3UnbrokenSuperLongWellRegionIdentifier_Site{i:02d}" for i in range(24))
        arr = np.arange(24 * 8 * 8, dtype=np.uint16).reshape(24, 8, 8)
        cls = _make_nd2_cls(
            arr,
            ("P", "Y", "X"),
            position_names=names,
            channel_specs=({"name": "GFP", "objective_name": "<h1>Obj</h1>"},),
            text_info={"date": "<b>2026-11-25</b>"},
        )
        p = tmp_path / "longpos.nd2"
        p.write_bytes(b"ND2")
        _patch_all(monkeypatch, cls)

        viewer = ViewerModel()
        widget = widget_mod.ND2ReaderWidget(PublicOnlyProxy(viewer))
        widget.setStyleSheet(get_stylesheet("dark"))
        qtbot.addWidget(widget)
        widget.show()
        empty_width = widget.minimumSizeHint().width()
        widget.set_path(str(p))

        assert widget.PANEL_MIN_WIDTH == 269
        assert widget.minimumSizeHint().width() <= empty_width
        assert widget._objective_label.textFormat() == Qt.TextFormat.PlainText
        assert widget._date_label.textFormat() == Qt.TextFormat.PlainText
        assert widget._layer_state_label.textFormat() == Qt.TextFormat.PlainText

        for width in (269, 331, 420):
            widget.resize(width, 700)
            qtbot.wait(20)
            for idx, cb in enumerate(widget._position_checkboxes):
                shown = cb.text()
                assert shown.startswith(f"pos{idx}"), f"width={width}: idx {idx} hidden in {shown!r}"
                assert names[idx] in cb.toolTip()

        # Binary search elision stays fast on 400 x 120-char names.
        fm = widget._position_checkboxes[0].fontMetrics()
        long_str = "A" * 120
        t0 = time.perf_counter()
        for _ in range(400):
            widget_mod._elide_middle(fm, long_str, 80)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 500.0


class TestCoreContrastAndMetadataDefensiveEdges:
    """Defensive edge cases for contrast range helpers, pooled samplers, and raw magnification reads."""

    def test_raw_objective_magnification_fallbacks_and_errors(self) -> None:
        # v2 file using ImageMetadataSeq|0
        h_v2 = types.SimpleNamespace(
            version=(2, 0),
            unstructured_metadata=lambda strip_prefix=True, include=None: {
                "ImageMetadataSeq|0": {"dObjectiveMag": 40.0}
            },
        )
        assert core._raw_objective_magnification(h_v2) == (40.0, True)

        # Fallback to zero-arg unstructured_metadata returning stripped ObjectiveMag
        h_stripped = types.SimpleNamespace(
            version=(3, 0),
            unstructured_metadata=lambda: {"ImageMetadataSeqLV|0": {"SLxPictureMetadata": {"ObjectiveMag": 60.0}}},
        )
        assert core._raw_objective_magnification(h_stripped) == (60.0, True)

        # Top-level dObjectiveMag, non-mapping return, and raising getter
        h_top = types.SimpleNamespace(unstructured_metadata=lambda strip_prefix=False: {"dObjectiveMag": 20.0})
        assert core._raw_objective_magnification(h_top) == (20.0, True)
        h_nonmap = types.SimpleNamespace(unstructured_metadata=lambda strip_prefix=False: ["not-a-map"])
        assert core._raw_objective_magnification(h_nonmap) == (None, False)

        def _boom(**_k):
            raise RuntimeError("corrupt chunk")

        h_err = types.SimpleNamespace(unstructured_metadata=_boom)
        assert core._raw_objective_magnification(h_err) == (None, False)

    def test_dtype_and_apply_contrast_limits_range_defensive_edges(self) -> None:
        assert core.dtype_contrast_range("not-a-dtype") is None
        assert core.dtype_contrast_range(np.dtype("object")) is None
        assert core.dtype_contrast_range(np.float32) == (0.0, 1.0)
        assert core.dtype_contrast_range(np.uint16, ("bad", "vals")) == (0.0, 65535.0)
        assert core._sampled_t_indices(0) == []

        # Missing dtype and unparseable contrast_limits handled safely
        no_dtype = types.SimpleNamespace(rgb=False, data=None, contrast_limits_range=(0.0, 1.0))
        core.apply_contrast_limits_range(no_dtype)
        assert no_dtype.contrast_limits_range == (0.0, 1.0)

        # Setter that mutates contrast_limits gets restored to original pair
        class _ClampingLayer:
            rgb = False
            name = "clamping"
            data = np.zeros((4, 4), dtype=np.uint16)

            def __init__(self) -> None:
                self._range = (10.0, 200.0)
                self.contrast_limits = (10.0, 200.0)

            @property
            def contrast_limits_range(self):
                return self._range

            @contrast_limits_range.setter
            def contrast_limits_range(self, val):
                self._range = val
                self.contrast_limits = (0.0, 1.0)

        cl = _ClampingLayer()
        core.apply_contrast_limits_range(cl)
        assert cl.contrast_limits_range == (0.0, 65535.0)
        assert cl.contrast_limits == (10.0, 200.0)

        # Setter error suppressed cleanly; unsupported dtype returns early
        class _FailLayer:
            rgb = False
            name = "fail"
            data = np.zeros((4, 4), dtype=np.uint16)
            contrast_limits = ("bad", "pair")

            @property
            def contrast_limits_range(self):
                return (0.0, 1.0)

            @contrast_limits_range.setter
            def contrast_limits_range(self, _val):
                raise RuntimeError("readonly")

        core.apply_contrast_limits_range(_FailLayer())
        obj_layer = types.SimpleNamespace(
            rgb=False, data=np.empty((2, 2), dtype=object), contrast_limits_range=(0.0, 1.0), contrast_limits=(0.0, 1.0)
        )
        core.apply_contrast_limits_range(obj_layer)
        assert obj_layer.contrast_limits_range == (0.0, 1.0)

    def test_pooled_contrast_samplers_empty_rgb_errors_and_axis_variants(self) -> None:
        assert core.sampled_channel_contrast_limits({}, ["Y", "X"]) == {}
        assert core.sampled_channel_contrast_limits({0: [np.zeros((8, 8))]}, ["Y", "X"], rgb=True) == {0: None}
        assert core.sampled_positions_contrast_limits(np.zeros((2, 8, 8)), ["P", "Y", "X"], {}) == {}
        assert core.sampled_positions_contrast_limits(np.zeros((2, 8, 8)), ["P", "Y", "X"], {0: [0]}, rgb=True) == {
            0: None
        }

        # Out-of-range position index and empty channel list skipped cleanly; non-C data delegates
        arr = np.arange(2 * 16 * 16, dtype=np.uint16).reshape(2, 16, 16)
        out = core.sampled_positions_contrast_limits(arr, ["P", "Y", "X"], {0: [0], 1: [], 99: [0]})
        assert out[0] is not None and out[0][0] < out[0][1]

        # Non-P array works in sampled_positions_contrast_limits
        arr_2d = np.arange(16 * 16, dtype=np.uint16).reshape(16, 16)
        out_2d = core.sampled_positions_contrast_limits(arr_2d, ["Y", "X"], {0: [0]})
        assert out_2d[0] is not None and out_2d[0][0] < out_2d[0][1]

        # Unexpected runtime error returns None while SourceChangedError propagates
        class _BadSlice:
            shape = (8, 8)

            def __getitem__(self, _idx):
                raise RuntimeError("decode error")

        assert core.sampled_channel_contrast_limits({0: [_BadSlice()]}, ["Y", "X"]) == {0: None}
        assert core.sampled_positions_contrast_limits(_BadSlice(), ["Y", "X"], {0: [0]}) == {0: None}

        class _ChangedSlice:
            shape = (8, 8)

            def __getitem__(self, _idx):
                raise core.SourceChangedError("changed")

        with pytest.raises(core.SourceChangedError):
            core.sampled_channel_contrast_limits({0: [_ChangedSlice()]}, ["Y", "X"])
        with pytest.raises(core.SourceChangedError):
            core.sampled_positions_contrast_limits(_ChangedSlice(), ["Y", "X"], {0: [0]})

    def test_restore_slider_clamps_to_nsteps_bound(self) -> None:
        dims = types.SimpleNamespace(
            ndim=3,
            nsteps=(5, 16, 16),
            current_step=(0, 0, 0),
        )
        widget_mod.ND2ReaderWidget._restore_slider(dims, (99, -3, 7))
        assert dims.current_step == (4, 0, 7)
