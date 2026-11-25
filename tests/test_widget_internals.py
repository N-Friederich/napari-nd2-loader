"""Metadata parsing, resample arithmetic and the widget controls around them.

The metadata helpers read ``nd2``'s object graph through chains of ``getattr``
with fallbacks, because that graph varies between files and between versions of
the reader. Those fallbacks are the point of the helpers, so they are exercised
directly against deliberately awkward stand-ins rather than through a load.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QLabel, QFileDialog

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings
from napari_nd2_loader._core import absolute_path, channel_labels
from napari_nd2_loader._widget import (
    ND2ReaderWidget,
    _joined,
    _format_voxel,
    _scaled_voxel,
    _safe_channel_names,
    _describe_file_error,
    _safe_position_names,
    _dtype_from_attributes,
)
from napari_nd2_loader._registry import METADATA_KEY

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file


@pytest.fixture(autouse=True)
def _isolate_settings():
    _settings.reset_for_testing()
    yield
    _settings.reset_for_testing()


def _widget(qtbot, monkeypatch, data=None, axes=("Z", "Y", "X"), voxel=(2.0, 0.5, 0.5), **kw):
    if data is None:
        data = np.zeros((4, 16, 16), dtype=np.uint16)
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(data, axes, voxel=voxel, channel_names=kw.get("channel_names", ("GFP", "RFP"))),
    )
    widget = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    # Shown, because napari shows a dock it adds and every modal this panel
    # raises is refused rather than asked when nobody can see it.
    widget.show()
    return widget


class TestChannelNames:
    """``metadata.channels[].channel.name``, with every link allowed to be absent."""

    def test_reads_the_nested_channel_name(self) -> None:
        metadata = types.SimpleNamespace(
            channels=[
                types.SimpleNamespace(channel=types.SimpleNamespace(name="GFP")),
                types.SimpleNamespace(channel=types.SimpleNamespace(name="RFP")),
            ]
        )
        assert _safe_channel_names(metadata, 2) == ["GFP", "RFP"]

    def test_falls_back_to_a_flat_name(self) -> None:
        metadata = types.SimpleNamespace(channels=[types.SimpleNamespace(channel=None, name="DAPI")])
        assert _safe_channel_names(metadata, 1) == ["DAPI"]

    def test_pads_when_the_file_names_fewer_channels_than_it_has(self) -> None:
        metadata = types.SimpleNamespace(channels=[types.SimpleNamespace(channel=types.SimpleNamespace(name="GFP"))])
        assert _safe_channel_names(metadata, 3) == ["GFP", "ch1", "ch2"]

    def test_truncates_when_it_names_more(self) -> None:
        metadata = types.SimpleNamespace(
            channels=[types.SimpleNamespace(channel=types.SimpleNamespace(name=f"c{i}")) for i in range(4)]
        )
        assert _safe_channel_names(metadata, 2) == ["c0", "c1"]

    def test_missing_metadata_yields_positional_names(self) -> None:
        assert _safe_channel_names(None, 2) == ["ch0", "ch1"]

    def test_metadata_that_raises_yields_positional_names(self) -> None:
        class _Exploding:
            @property
            def channels(self):
                raise RuntimeError("unreadable")

        assert _safe_channel_names(_Exploding(), 2) == ["ch0", "ch1"]


class TestPositionNames:
    """Positions come from XYPosLoop in experiment, with metadata fallback and 0-based index first."""

    def test_reads_xy_pos_loop_experiment_points(self) -> None:
        experiment = [
            types.SimpleNamespace(
                type="XYPosLoop",
                parameters=types.SimpleNamespace(
                    points=[
                        types.SimpleNamespace(name="A1"),
                        types.SimpleNamespace(name=None),
                        types.SimpleNamespace(name="B2"),
                    ]
                ),
            )
        ]
        assert _safe_position_names(None, 3, experiment=experiment) == ["pos0 \u00b7 A1", "pos1", "pos2 \u00b7 B2"]

    def test_reads_fields_of_view(self) -> None:
        metadata = types.SimpleNamespace(
            fields_of_view=[types.SimpleNamespace(name="well A1"), types.SimpleNamespace(name="well A2")]
        )
        assert _safe_position_names(metadata, 2) == ["pos0 \u00b7 well A1", "pos1 \u00b7 well A2"]

    def test_falls_back_to_positions(self) -> None:
        metadata = types.SimpleNamespace(fields_of_view=None, positions=[types.SimpleNamespace(name=None, label="P1")])
        assert _safe_position_names(metadata, 1) == ["pos0 \u00b7 P1"]

    def test_unnamed_positions_get_an_index(self) -> None:
        metadata = types.SimpleNamespace(
            fields_of_view=[types.SimpleNamespace(name=None, label=None), types.SimpleNamespace(name="B")]
        )
        assert _safe_position_names(metadata, 2) == ["pos0", "pos1 \u00b7 B"]

    def test_missing_metadata_yields_positional_names(self) -> None:
        assert _safe_position_names(None, 3) == ["pos0", "pos1", "pos2"]


class TestDtype:
    """Bit depth is reported under one of three attribute names."""

    @pytest.mark.parametrize(
        ("bits", "expected"),
        [(8, np.uint8), (16, np.uint16), (32, np.float32)],
    )
    def test_known_depths(self, bits, expected) -> None:
        attributes = types.SimpleNamespace(bitsPerComponentInMemory=bits)
        assert _dtype_from_attributes(attributes) == np.dtype(expected)

    def test_falls_back_through_the_alternative_attribute_names(self) -> None:
        attributes = types.SimpleNamespace(bitsPerComponentInMemory=None, bitsPerComponentSignificant=8)
        assert _dtype_from_attributes(attributes) == np.dtype(np.uint8)

    def test_an_unknown_depth_assumes_the_common_case(self) -> None:
        """16-bit is what Nikon cameras almost always produce."""
        assert _dtype_from_attributes(types.SimpleNamespace()) == np.dtype(np.uint16)


class TestSmallHelpers:
    def test_format_voxel_says_uncalibrated_rather_than_showing_a_number(self) -> None:
        """The unit is on the line, not on each number."""
        assert _format_voxel(None) == "uncalibrated"
        assert _format_voxel(0.25) == "0.25"

    def test_scaled_voxel_keeps_unknown_unknown(self) -> None:
        assert _scaled_voxel(None, 4.0) is None
        assert _scaled_voxel(2.0, 4.0) == 0.5

    def test_a_missing_file_is_described_as_missing(self) -> None:
        message = _describe_file_error("/data/x.nd2", FileNotFoundError(2, "No such file"))
        assert "does not exist" in message
        assert "x.nd2" in message

    def test_a_failure_with_no_message_still_names_something(self) -> None:
        message = _describe_file_error("/data/x.nd2", ValueError())
        assert "ValueError" in message


class TestKeepRatio:
    """Manual reshape's keep-ratio arithmetic, which silently skews data if wrong."""

    @pytest.mark.parametrize(
        ("keep_ratio", "expected_z", "expected_x"),
        [(True, 5, 40), (False, 10, 80)],
    )
    def test_changing_one_axis_scales_the_others_proportionally(
        self, qtbot, monkeypatch, keep_ratio, expected_z, expected_x
    ) -> None:
        """With the ratio kept, halving Y halves Z and X too; with it off they stay put."""
        widget = _widget(qtbot, monkeypatch, np.zeros((10, 40, 80), np.uint16))
        widget.set_path("f.nd2")
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(keep_ratio)

        widget._target_y_spin.setValue(20)  # half of 40

        assert widget._target_z_spin.value() == expected_z
        assert widget._target_x_spin.value() == expected_x

    def test_axes_the_file_lacks_are_disabled(self, qtbot, monkeypatch) -> None:
        """A 2D file has no Z to reshape, so its spinbox is not offered."""
        widget = _widget(qtbot, monkeypatch, np.zeros((16, 16), np.uint16), axes=("Y", "X"))
        widget.set_path("f.nd2")

        assert widget._target_z_spin.isEnabled() is False
        assert widget._target_y_spin.isEnabled() is True

    def test_targets_are_seeded_from_the_file_shape(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((6, 24, 32), np.uint16))
        widget.set_path("f.nd2")

        assert widget._target_z_spin.value() == 6
        assert widget._target_y_spin.value() == 24
        assert widget._target_x_spin.value() == 32

    def test_manual_reshape_changes_the_loaded_shape(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((8, 32, 32), np.uint16))
        widget.set_path("f.nd2")
        widget._resample_iso_radio.setChecked(False)
        widget._resample_custom_radio.setChecked(True)
        widget._keep_ratio_checkbox.setChecked(False)
        widget._memory_eager_radio.setChecked(True)
        for spin, value in (
            (widget._target_z_spin, 4),
            (widget._target_y_spin, 16),
            (widget._target_x_spin, 16),
        ):
            spin.setValue(value)

        widget._load_into_napari()

        assert np.asarray(widget.viewer.layers[0].data).shape == (4, 16, 16)


class TestLoadingStrategy:
    """One resolved strategy, and everything on screen derived from it."""

    @pytest.mark.parametrize(
        ("axes", "expected_mode", "because_of_t"),
        [(("T", "Y", "X"), "lazy", True), (("Z", "Y", "X"), "eager", False)],
    )
    def test_a_timeseries_resolves_to_lazy_and_says_why(
        self, qtbot, monkeypatch, axes, expected_mode, because_of_t
    ) -> None:
        """A timeseries is a reason for lazy, not a reason to leave Auto.

        The control stays on Auto either way. A file of the same size with no T
        axis leaves Auto to choose on size, and the reason names no T axis.
        """
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16), axes=axes)
        widget.set_path("f.nd2")

        strategy = widget.resolve_strategy()
        mode, reason = strategy.mode, strategy.reason
        assert widget._memory_auto_radio.isChecked() is True
        assert mode == expected_mode
        assert ("time series" in reason) is because_of_t
        if because_of_t:
            assert "because this is a time series" in reason
            assert "Loading it into memory would take" in reason, (
                "the line still says what the other choice would have cost"
            )

    def test_auto_chooses_lazy_when_the_selection_does_not_fit(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 32, 32), np.uint16), axes=("Z", "Y", "X"))
        widget.set_path("f.nd2")
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)

        strategy = widget.resolve_strategy()
        mode, reason = strategy.mode, strategy.reason
        assert mode == "lazy"
        assert reason.startswith("Automatic will use a virtual stack.")
        assert "Loading it into memory would take" in reason
        assert "time series" not in reason, "memory was the reason, and the line says which"

    @pytest.mark.parametrize(
        ("radio", "expected_mode", "expected_texts"),
        [
            ("_memory_lazy_radio", "lazy", ("Virtual stack:",)),
            ("_memory_eager_radio", "eager", ("Load into memory:", "free)")),
            ("_memory_auto_radio", "eager", ("Automatic will load into memory:", "free)")),
        ],
    )
    def test_the_reason_matches_the_resolved_mode(
        self, qtbot, monkeypatch, radio, expected_mode, expected_texts
    ) -> None:
        """An in-memory line says what goes into memory and how much is free."""
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        getattr(widget, radio).setChecked(True)

        strategy = widget.resolve_strategy()
        mode, reason = strategy.mode, strategy.reason
        assert mode == expected_mode
        for expected_text in expected_texts:
            assert expected_text in reason
        assert widget._strategy_label.text() == reason

    @pytest.mark.parametrize(
        ("radio", "enabled"),
        [("_memory_lazy_radio", False), ("_memory_eager_radio", True), ("_memory_auto_radio", True)],
    )
    def test_the_resampling_group_follows_the_resolved_mode(self, qtbot, monkeypatch, radio, enabled) -> None:
        """Enabled state and reason text come from one value, so they cannot disagree."""
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        getattr(widget, radio).setChecked(True)

        mode = widget.resolve_strategy().mode
        assert widget._resample_box.isEnabled() is enabled
        assert widget._resample_box.isEnabled() is (mode == "eager")

    def test_the_strategy_line_tracks_the_selection(self, qtbot, monkeypatch) -> None:
        """The line is recomputed from the ticks, so unticking a channel can flip it."""
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 32, 32), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)

        # Free RAM just under the two-channel estimate, so the selection decides.
        both = widget._estimate_data_bytes()
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: int(both * 1.5))

        widget._update_result_shape_labels()
        assert widget.resolve_strategy().mode == "lazy"
        assert widget._strategy_label.text().startswith("Automatic will use a virtual stack")

        widget._channel_checkboxes[1].setChecked(False)
        assert widget.resolve_strategy().mode == "eager"
        assert widget._strategy_label.text().startswith("Automatic will load into memory:")
        assert widget._resample_box.isEnabled() is True

    def test_forced_eager_beyond_ram_is_flagged(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        widget._memory_eager_radio.setChecked(True)

        assert widget._forced_eager_over_budget() is True
        assert "more than is free" in widget._strategy_label.text()

    def test_auto_never_asks_for_confirmation(self, qtbot, monkeypatch) -> None:
        """The warning belongs to an explicit choice; Auto would have picked lazy."""
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)

        assert widget._memory_auto_radio.isChecked() is True
        assert widget._forced_eager_over_budget() is False

    def test_the_ram_estimate_tracks_the_channel_selection(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 32, 32), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)

        both = widget._estimate_data_bytes()
        widget._channel_checkboxes[1].setChecked(False)

        assert widget._estimate_data_bytes() == both // 2

    def test_nothing_selected_estimates_nothing(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 32, 32), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(False)

        assert widget._estimate_data_bytes() == 0
        assert "Nothing to load" in widget._summary_label.text()


class TestBrowse:
    """The file dialog is monkeypatched so nothing can block a test run."""

    def test_choosing_a_file_reads_its_metadata(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("/data/chosen.nd2", "")))

        widget._browse_file()

        # What set_path stores: absolute on this platform, so with a drive letter
        # and backslashes on Windows.
        assert widget._file_edit.text() == absolute_path("/data/chosen.nd2")
        # Plain-English Fiji size line.
        assert "16 \u00d7 16 pixels" in widget._axes_label.text()
        assert "4 slices (Z)" in widget._axes_label.text()
        assert "16-bit" in widget._axes_label.text()

    def test_a_hidden_panel_is_told_rather_than_shown_a_chooser(self, qtbot, monkeypatch) -> None:
        """A file chooser opened with no window behind it blocks a script for ever.

        The dialog is patched to raise rather than to return a path, because a
        test that pins the guard by making the dialog harmless proves nothing
        about whether the guard runs.
        """
        widget = _widget(qtbot, monkeypatch)
        widget.hide()
        said: list[str] = []
        widget._notify = said.append

        def never(*_args, **_kwargs):
            raise AssertionError("the chooser was opened with nobody to look at it")

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(never))

        widget._browse_file()

        assert said and "no window to put a file chooser on" in said[0]
        assert "set_path" in said[0], "a refusal has to name the way round"
        assert widget._file_edit.text() == ""

    def test_an_empty_path_is_ignored(self, qtbot, monkeypatch) -> None:
        """A cancelled chooser hands back an empty path, which is the same no-op."""
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("")

        assert widget._file_edit.text() == ""

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))
        widget._browse_file()

        assert widget._file_edit.text() == ""
        assert widget._axes_label.text() == "-"


class TestBlankChannels:
    def test_the_filter_matches_names_not_pixels(self, qtbot, monkeypatch) -> None:
        """A channel full of zeros is kept if its name does not look blank.

        The rule is name-based, as the README states. A content scan would be a
        different and much slower feature.
        """
        data = np.zeros((2, 8, 8), np.uint16)
        data[0] = 500  # first channel has signal, second is genuinely empty
        widget = _widget(qtbot, monkeypatch, data, axes=("C", "Y", "X"), channel_names=("GFP", "RFP"))
        widget.set_path("f.nd2")

        assert widget._selected_channels() == [0, 1]


class TestBlankChannelButton:
    """One shot, no memory. All means all."""

    def _widget_with_blanks(self, qtbot, monkeypatch):
        data = np.zeros((4, 4, 8, 8), np.uint16)
        widget = _widget(
            qtbot,
            monkeypatch,
            data,
            axes=("C", "Z", "Y", "X"),
            channel_names=("Blank", "GFP", "blank", "RFP"),
        )
        widget.set_path("f.nd2")
        return widget

    def test_blanks_start_unticked_when_a_file_is_opened(self, qtbot, monkeypatch) -> None:
        widget = self._widget_with_blanks(qtbot, monkeypatch)
        assert widget._selected_channels() == [1, 3]

    def test_a_file_whose_channels_all_read_blank_starts_with_all_ticked(self, qtbot, monkeypatch) -> None:
        """The reader loads such a file whole, so the panel starts the same way.

        The exception lives in one place, `_core._ALL_BLANK_LOADS_EVERY_CHANNEL`,
        and the test below is the other half of it.
        """
        data = np.zeros((3, 8, 8), np.uint16)
        widget = _widget(qtbot, monkeypatch, data, axes=("C", "Y", "X"), channel_names=("Blank", "", "blank"))
        widget.set_path("f.nd2")
        assert widget._selected_channels() == [0, 1, 2]
        widget._untick_blank_channels()
        assert widget._selected_channels() == [], "the button, pressed by hand, still means what it says"

    def test_the_all_blank_exception_is_one_flag_and_the_panel_obeys_it(self, qtbot, monkeypatch) -> None:
        """Flipped off, the rule applies strictly and the panel opens with nothing ticked."""
        monkeypatch.setattr(widget_module, "_ALL_BLANK_LOADS_EVERY_CHANNEL", False)
        data = np.zeros((3, 8, 8), np.uint16)
        widget = _widget(qtbot, monkeypatch, data, axes=("C", "Y", "X"), channel_names=("Blank", "", "blank"))
        widget.set_path("f.nd2")
        assert widget._selected_channels() == []

    def test_all_means_all(self, qtbot, monkeypatch) -> None:
        widget = self._widget_with_blanks(qtbot, monkeypatch)
        widget._set_all_channels(True)
        assert widget._selected_channels() == [0, 1, 2, 3]

    def test_the_button_unticks_blanks_again(self, qtbot, monkeypatch) -> None:
        widget = self._widget_with_blanks(qtbot, monkeypatch)
        widget._set_all_channels(True)
        widget._untick_blank_channels()
        assert widget._selected_channels() == [1, 3]

    def test_it_leaves_a_hand_unticked_channel_alone(self, qtbot, monkeypatch) -> None:
        widget = self._widget_with_blanks(qtbot, monkeypatch)
        widget._channel_checkboxes[1].setChecked(False)  # GFP, by hand
        widget._untick_blank_channels()
        assert widget._selected_channels() == [3], "pressing it must not re-tick anything"

    def test_it_is_case_insensitive_and_matches_whole_names_only(self, qtbot, monkeypatch) -> None:
        """The match is on the whole name, case-folded, never on a substring.

        The rule decides whether a channel is loaded at all rather than only
        whether a box starts ticked, so a name that merely contains one of the
        words has to survive it, and so does BACKGROUND, which is a channel
        another lab means to keep.

        Both words in the set are here, in a case neither is written in, each
        with a near miss beside it.
        """
        widget = _widget(
            qtbot,
            monkeypatch,
            np.zeros((7, 8, 8), np.uint16),
            axes=("C", "Y", "X"),
            channel_names=("BLANK", "Nonesuch", "GFP", "BACKGROUND", "blanket", "BLACK", "blackout"),
        )
        widget.set_path("f.nd2")
        assert widget._selected_channels() == [1, 2, 3, 4, 6], "only the whole names BLANK and BLACK are blanks"

    def test_black_is_in_the_set_because_nikon_writes_it_for_no_probe(self, qtbot, monkeypatch) -> None:
        """The channel names of this project's own sample, in the file's order.

        The two Black channels of `StainingA_SphereCtrl_006.nd2` are sensor
        noise. Written out here so that taking "black" out of the set fails on a
        real file rather than on an invented one.
        """
        widget = _widget(
            qtbot,
            monkeypatch,
            np.zeros((4, 8, 8), np.uint16),
            axes=("C", "Y", "X"),
            channel_names=("Black", "mCherry", "Black", "Cy5"),
        )
        widget.set_path("f.nd2")
        assert widget._selected_channels() == [1, 3], "the two Black channels must start unticked"


class TestMultipositionDefault:
    """Fifteen layers on one spot is a pile, not a picture."""

    def _multi(self, qtbot, monkeypatch, positions=3):
        data = np.zeros((positions, 2, 4, 8, 8), np.uint16)
        widget = _widget(qtbot, monkeypatch, data, axes=("P", "C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        return widget

    @pytest.mark.parametrize("positions", [3, 1])
    def test_only_the_first_position_is_ticked(self, qtbot, monkeypatch, positions) -> None:
        """The default is one position, and all of them are one click away.

        The single-position row is not the first-ticked rule at all: the stand-in
        drops a size-1 P axis, so there is no position list, and what it pins is
        the fallback in `_selected_positions` that answers [0] when there are no
        boxes to read.
        """
        widget = self._multi(qtbot, monkeypatch, positions=positions)
        assert widget._selected_positions() == [0]

        widget._set_all_positions(True)
        assert widget._selected_positions() == list(range(positions))

    def test_several_positions_load_as_a_gallery(self, qtbot, monkeypatch) -> None:
        """More than one position of a file in the viewer is a gallery by default.

        Through napari's own grid, one composite per tile: the stride is the
        number of channels loaded per position, negative so the tiles follow the
        layer list from the top and position 0 is the first tile. No transform
        is touched, so every coordinate later measured is still the file's.
        """
        widget = self._multi(qtbot, monkeypatch)
        assert widget.viewer.grid.enabled is False
        widget._set_all_positions(True)
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

        assert len(widget.viewer.layers) == 6
        assert (widget.viewer.grid.enabled, widget.viewer.grid.stride) == (True, -2)
        assert all(tuple(layer.scale) == (1.0, 1.0, 1.0) for layer in widget.viewer.layers)
        assert "3 positions are shown side by side" in widget._layer_state_label.text()

    def test_one_position_is_no_gallery(self, qtbot, monkeypatch) -> None:
        widget = self._multi(qtbot, monkeypatch)
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

        assert len(widget.viewer.layers) == 2
        assert widget.viewer.grid.enabled is False
        assert "side by side" not in widget._layer_state_label.text()

    def test_a_viewer_already_in_grid_mode_is_still_left_alone(self, qtbot, monkeypatch) -> None:
        widget = self._multi(qtbot, monkeypatch)
        widget.viewer.grid.enabled = True
        widget.viewer.grid.stride = 7
        widget._set_all_positions(True)
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

        assert widget.viewer.grid.enabled is True
        assert widget.viewer.grid.stride == 7

    def test_the_units_choice_does_not_touch_loaded_layers(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()
        layer = widget.viewer.layers[0]
        assert layer.scale == (1.0, 1.0, 1.0)

        widget._units_physical_radio.setChecked(True)

        assert layer.scale == (1.0, 1.0, 1.0), "changing the setting must not retag existing layers"

    def test_the_state_line_reflects_the_loaded_group(self, qtbot, monkeypatch) -> None:
        """The state line tracks the loaded group across an Update units switch."""
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

        assert "1 layer, px" in widget._layer_state_label.text()

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert "1 layer, µm" in widget._layer_state_label.text()

    def test_the_whole_group_flips_together_through_update(self, qtbot, monkeypatch) -> None:
        """Every layer of a file rescales together through Update."""
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 8, 8), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()
        assert len(widget.viewer.layers) == 2

        first, second = widget.viewer.layers
        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert tuple(first.scale) == tuple(second.scale), "whole file moves together"
        assert "2 layers, all µm" in widget._layer_state_label.text()

    def test_a_hand_edited_layer_is_reported_as_hand_edited(self, qtbot, monkeypatch) -> None:
        """The mode is recorded rather than read off the numbers; a hand edit is named separately."""
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 8, 8), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()
        assert len(widget.viewer.layers) == 2

        widget.viewer.layers[0].scale = (2.0, 0.5, 0.5)
        widget._update_layer_state_label()

        assert "1 changed by hand" in widget._layer_state_label.text()
        assert "all px" in widget._layer_state_label.text()

    def test_nothing_loaded_says_so(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget.viewer.layers.selection.clear()
        widget._update_layer_state_label()

        assert widget._layer_state_label.text() == "No ND2 layers loaded."

    def test_a_foreign_selection_resolves_to_nothing(self, qtbot, monkeypatch) -> None:
        """Selecting someone else's layer reports a foreign selection in the state line."""
        from ._fakes import FakeLayer

        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

        foreign = FakeLayer(np.zeros((4, 4), np.uint8), name="labels", scale=(1.0, 1.0))
        widget.viewer.layers.append(foreign)
        widget.viewer.layers.selection.select_only(foreign)

        widget._update_layer_state_label()
        assert widget._layer_state_label.text() == "The selected layers were not loaded by this plugin."

    def test_nothing_selected_falls_back_to_the_most_recent_group(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()
        first_load = list(widget.viewer.layers)
        widget._load_into_napari()
        second_load = [layer for layer in widget.viewer.layers if layer not in first_load]

        widget.viewer.layers.selection.clear()
        widget.viewer.layers.selection.active = None

        assert widget._resolve_load_group().layers == second_load


class TestListSizing:
    """A short list is shown whole. A long one gets its own scroll bar."""

    def test_a_long_position_list_scrolls(self, qtbot, monkeypatch) -> None:
        """96-well plate files are real: nd2's own samples include them."""
        widget = _widget(qtbot, monkeypatch, np.zeros((20, 8, 8), np.uint16), axes=("P", "Y", "X"))
        widget.set_path("f.nd2")

        assert len(widget._position_checkboxes) == 20
        policy = widget._positions_scroll.verticalScrollBarPolicy()
        assert policy == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    @pytest.mark.parametrize(
        ("axes", "shape", "attr", "count"),
        [
            (("C", "Y", "X"), (8, 8, 8), "_channels_scroll", 8),
            (("P", "Y", "X"), (10, 8, 8), "_positions_scroll", 10),
        ],
    )
    def test_the_grid_is_tall_enough_to_show_its_rows(self, qtbot, monkeypatch, axes, shape, attr, count) -> None:
        """A list has to be tall enough for the rows it holds.

        Qt reports a zero size hint for a container whose layout has not run yet,
        so a height read straight after the rows are added clips every one of
        them: the checkboxes sit at the right geometry inside a 1 px viewport.
        """
        widget = _widget(qtbot, monkeypatch, np.zeros(shape, np.uint16), axes=axes)
        widget.set_path("f.nd2")

        area = getattr(widget, attr)
        rows = (count + widget.LIST_COLUMNS - 1) // widget.LIST_COLUMNS
        assert area.height() >= rows * widget.ROW_HEIGHT, f"{attr} collapsed to {area.height()} px"
        # A list this short is shown whole, so it never gets a scroll bar.
        assert area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff


class TestUnitsRefit:
    """Switching units rescales the layers, so the view has to follow."""

    def _loaded(self, qtbot, monkeypatch):
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 8, 8), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()
        return widget

    def test_the_view_is_refitted_and_the_angles_kept(self, qtbot, monkeypatch) -> None:
        """The scale change is anisotropic, so there is no factor to scale zoom by.

        On this file Z goes up by 2.0 while Y and X go down by 0.5. reset_view
        fits the new extents. The angles go back because reset_view straightens
        the camera too, and a volume seen face-on shows no Z stretch at all.
        """
        widget = self._loaded(qtbot, monkeypatch)
        viewer = widget.viewer
        viewer.camera.angles = (-22.2, -41.8, 48.8)
        before = viewer.reset_view_calls

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert viewer.reset_view_calls == before + 1
        assert viewer.camera.angles == (-22.2, -41.8, 48.8), "orientation kept"

        # Applying the same direction again rescales nothing, so the view is left alone.
        widget._update_into_napari()
        assert viewer.reset_view_calls == before + 1, "nothing changed, so nothing moved"

    def test_refitting_does_not_touch_the_selection(self, qtbot, monkeypatch) -> None:
        """The layer controls go blank on an ambiguous multi-layer selection."""
        widget = self._loaded(qtbot, monkeypatch)
        viewer = widget.viewer
        before = list(viewer.layers.selection)
        active = viewer.layers.selection.active

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert list(viewer.layers.selection) == before
        assert viewer.layers.selection.active is active


class TestPanelWidth:
    """No line in the panel may decide how wide the panel is.

    The panel asks the dock for what its content needs plus the scroll bar and
    margins around it, and nothing that varies with the file may move that
    number: the file row elides, the state line elides, every long sentence
    wraps. A width a filename could widen clips every other line in the panel at
    the dock's default width.
    """

    LONG_NAME = "mESC_Goettingen_Control_Day1_Experiment1_Replicate1_001.nd2"

    def _loaded(self, qtbot, monkeypatch, name: str):
        widget = _widget(qtbot, monkeypatch, np.zeros((3, 8, 64, 64), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path(f"/data/{name}")
        widget._set_all_channels(True)
        widget._memory_lazy_radio.setChecked(True)
        widget._load_into_napari()
        return widget

    def test_a_long_filename_does_not_widen_the_panel(self, qtbot, monkeypatch) -> None:
        """A word-wrapped label still demands its widest unbreakable word, and a
        button demands its whole text. A filename is one word, so a long name
        widens the panel past the dock and clips every line in it mid-word unless
        the row elides."""
        assert len(self.LONG_NAME) >= 60 - 2
        short = self._loaded(qtbot, monkeypatch, "a.nd2")
        long = self._loaded(qtbot, monkeypatch, self.LONG_NAME)

        assert long.sizeHint().width() == short.sizeHint().width()
        assert long.minimumSizeHint().width() == short.minimumSizeHint().width()
        content = long.minimumSizeHint().width() - long._chrome_width()
        for label in long.findChildren(QLabel):
            if label.wordWrap():
                assert label.minimumSizeHint().width() <= content, label.text()[:60]

    def test_the_file_row_asks_for_a_few_characters_and_keeps_the_name(self, qtbot, monkeypatch) -> None:
        widget = self._loaded(qtbot, monkeypatch, self.LONG_NAME)
        (row,) = widget.findChildren(widget_module._ElidingButton)

        assert row.full_text() == self.LONG_NAME
        assert row.minimumSizeHint().width() < row.fontMetrics().horizontalAdvance(self.LONG_NAME)
        # How many characters fit is a fact about the font, which differs per
        # platform, so the shape is pinned and not a count: a prefix of the name,
        # three dots, a suffix of it.
        head, dots, tail = row.text().partition("...")
        assert dots and head and tail, row.text()
        assert self.LONG_NAME.startswith(head) and self.LONG_NAME.endswith(tail), row.text()

    def test_the_filename_is_elided_in_the_middle(self, qtbot, monkeypatch) -> None:
        """Both ends carry meaning: the acquisition at the front, position and
        channel at the back."""
        widget = self._loaded(qtbot, monkeypatch, self.LONG_NAME)

        text = widget._layer_state_label.text()
        name, sep, _rest = text.partition(": 3 layers")
        assert sep, text
        head, dots, tail = name.partition("...")
        assert dots and head and tail, text
        assert self.LONG_NAME.startswith(head) and self.LONG_NAME.endswith(tail), text

    def test_the_panel_asks_for_its_content_and_all_of_its_height(self, qtbot, monkeypatch) -> None:
        """The hint is the content plus the chrome around it, and the height is the
        whole content. napari 0.9.0 gives a plugin panel a Maximum vertical
        policy, under which a dock is never taller than this hint, and Qt caps a
        scroll area's own hint at 24 lines."""
        widget = self._loaded(qtbot, monkeypatch, "a.nd2")

        assert widget.minimumSizeHint().width() == widget._inner.minimumSizeHint().width() + widget._chrome_width()
        assert widget.sizeHint().width() == widget.minimumSizeHint().width()
        assert widget.minimumSizeHint().width() >= widget.PANEL_MIN_WIDTH
        assert widget.sizeHint().height() >= widget._inner.sizeHint().height()
        assert widget.sizeHint().height() > 24 * widget.fontMetrics().height()


def test_the_layer_state_line_survives_a_numpy_scale(qtbot, monkeypatch) -> None:
    """napari hands back layer.scale as a numpy array, not a tuple.

    The stand-ins use tuples, so `scale or ()` passes here and raises
    "truth value of an array with more than one element is ambiguous" on a real
    viewer -- from inside an event callback, where it surfaces as an unhandled
    exception rather than as a failure.
    """
    widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
    widget.set_path("f.nd2")
    widget._memory_eager_radio.setChecked(True)
    widget._load_into_napari()

    layer = widget.viewer.layers[0]
    layer.scale = np.array([1.0, 1.0, 1.0])

    widget._update_layer_state_label()  # must not raise

    assert "1 layer, px" in widget._layer_state_label.text()

    # A numpy scale that disagrees with the recorded mode has to be compared
    # elementwise too, and the comparison is where the ambiguous truth value
    # would come back.
    layer.scale = np.array([2.0, 0.5, 0.5])
    widget._update_layer_state_label()
    assert "1 changed by hand" in widget._layer_state_label.text()


class TestEagerOverBudgetDialog:
    """The confirmation before an eager load the machine cannot hold."""

    def _over_budget(self, qtbot, monkeypatch):
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 32, 32), np.uint16))
        widget.set_path("f.nd2")
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        widget._memory_eager_radio.setChecked(True)
        return widget

    @pytest.mark.parametrize(("answer", "loads"), [("Cancel", False), ("Ok", True)])
    def test_cancelling_loads_nothing(self, qtbot, monkeypatch, answer, loads) -> None:
        """Cancel loads nothing and confirming goes ahead; either way it was asked."""
        widget = self._over_budget(qtbot, monkeypatch)
        asked = []

        def _answer(*args, **kwargs):
            asked.append(True)
            return getattr(widget_module.QMessageBox.StandardButton, answer)

        monkeypatch.setattr(widget_module.QMessageBox, "warning", staticmethod(_answer))

        widget._load_into_napari()

        assert asked, "an eager load past free memory must ask first"
        assert bool(widget.viewer.layers) is loads

    def test_a_load_within_budget_never_asks(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)

        def _unexpected(*args, **kwargs):
            raise AssertionError("must not ask when the load fits")

        monkeypatch.setattr(widget_module.QMessageBox, "warning", staticmethod(_unexpected))

        widget._load_into_napari()

        assert widget.viewer.layers


class TestMemoryTexts:
    """One resolved state, four sentences, and the same numbers in the summary."""

    def _widget_for(self, qtbot, monkeypatch, axes=("Z", "Y", "X"), shape=(4, 32, 32)):
        widget = _widget(qtbot, monkeypatch, np.zeros(shape, np.uint16), axes=axes)
        widget.set_path("f.nd2")
        return widget

    def test_forced_lazy_reports_the_lazy_cost_not_the_eager_one(self, qtbot, monkeypatch) -> None:
        """The eager figure is a number a lazy load never allocates."""
        widget = self._widget_for(qtbot, monkeypatch)
        widget._memory_lazy_radio.setChecked(True)

        strategy = widget.resolve_strategy()
        assert strategy.reason.startswith("Virtual stack:")
        assert "read to open" in strategy.reason, "a virtual stack still reads, and the line has to say so"
        assert "per plane shown" in strategy.reason
        assert strategy.plane_bytes < strategy.eager_bytes
        assert strategy.stack_bytes <= strategy.eager_bytes

    def test_the_line_says_what_loading_costs_before_anything_is_on_screen(self, qtbot, monkeypatch) -> None:
        """The figure the line quotes is what insertion really costs, not a
        per-layer plane."""
        widget = self._widget_for(qtbot, monkeypatch, axes=("C", "Z", "Y", "X"), shape=(3, 4, 16, 16))
        widget._set_all_channels(True)
        widget._memory_lazy_radio.setChecked(True)

        strategy = widget.resolve_strategy()

        assert strategy.insert_bytes > 0, "a virtual stack is not free"
        assert widget._format_bytes(strategy.insert_bytes) in strategy.reason
        assert widget._format_bytes(strategy.insert_bytes) in widget._summary_text(strategy)
        assert "virtual stack" in widget._summary_label.text(), "the summary names the mode as well"

    def test_one_position_names_the_3d_total_as_the_eager_figure(self, qtbot, monkeypatch) -> None:
        """One position and no T: the stacks are one volume, and their total is
        exactly what loading into memory would cost, so the line says it once."""
        widget = self._widget_for(qtbot, monkeypatch, axes=("C", "Z", "Y", "X"), shape=(3, 4, 32, 32))
        widget._set_all_channels(True)
        widget._memory_lazy_radio.setChecked(True)

        strategy = widget.resolve_strategy()
        assert strategy.stack_bytes * strategy.layers == strategy.eager_bytes
        assert "The 3D view reads all 3 stacks" in strategy.reason
        assert "the same as loading into memory" in strategy.reason
        assert "Loading into memory would take" not in strategy.reason, "said once, not twice"

    def test_several_positions_report_one_stack_at_a_time(self, qtbot, monkeypatch) -> None:
        """With several positions the total is not what 3D pulls: the hook
        computes the active layer's volume and the sliders decide which."""
        widget = self._widget_for(qtbot, monkeypatch, axes=("P", "Z", "Y", "X"), shape=(3, 4, 32, 32))
        widget._set_all_positions(True)
        widget._memory_lazy_radio.setChecked(True)

        strategy = widget.resolve_strategy()
        assert "per stack" in strategy.reason
        assert "The 3D view reads" in strategy.reason
        assert "the same as loading into memory" not in strategy.reason
        assert "Loading into memory would take" in strategy.reason

    def test_unknown_free_memory_resolves_auto_to_lazy(self, qtbot, monkeypatch) -> None:
        """Automatic answers 'does loading into memory fit?'. With no reading, it uses a virtual stack."""
        widget = self._widget_for(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: None)

        strategy = widget.resolve_strategy()

        assert strategy.mode == "lazy"
        assert strategy.free_bytes is None
        assert "free memory could not be read" in strategy.reason
        assert "GB free" not in strategy.reason

        # The timer's own callback reaches the same state, and must not raise
        # on a None reading either.
        widget._on_memory_tick()
        widget._on_memory_tick()
        assert "free memory could not be read" in widget._strategy_label.text()

    def test_unknown_free_memory_still_allows_forced_eager(self, qtbot, monkeypatch) -> None:
        """Eager was asked for explicitly, so it happens -- it just claims nothing."""
        widget = self._widget_for(qtbot, monkeypatch)
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: None)
        widget._memory_eager_radio.setChecked(True)

        strategy = widget.resolve_strategy()

        assert strategy.mode == "eager"
        assert "free memory unknown" in strategy.reason
        assert "more than is free" not in strategy.reason
        assert widget._forced_eager_over_budget() is False, "no threshold, so no dialog"

    def test_a_file_without_z_has_no_3d_stack_to_report(self, qtbot, monkeypatch) -> None:
        widget = self._widget_for(qtbot, monkeypatch, axes=("Y", "X"), shape=(32, 32))
        widget._memory_lazy_radio.setChecked(True)

        strategy = widget.resolve_strategy()
        assert strategy.stack_bytes == 0
        assert "in 3D" not in strategy.reason

    def test_sizes_below_a_megabyte_are_not_reported_as_zero(self, qtbot, monkeypatch) -> None:
        widget = self._widget_for(qtbot, monkeypatch, axes=("Y", "X"), shape=(8, 8))
        assert widget._format_bytes(widget._estimate_data_bytes()).endswith("KB")

    def test_the_plane_figure_is_the_whole_frame_channels_included(self, qtbot, monkeypatch) -> None:
        """nd2 chunks a whole frame, which is every channel at once.

        The split into per-channel layers is np.take over the same graph, so
        reading one channel's plane still pulls the whole frame off disk. The
        figure is therefore not divided by the channel count.
        """
        widget = _widget(qtbot, monkeypatch, np.zeros((3, 4, 16, 16), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)
        widget._memory_lazy_radio.setChecked(True)

        strategy = widget.resolve_strategy()
        one_plane = 16 * 16 * np.dtype(np.uint16).itemsize

        assert strategy.plane_bytes == one_plane * 3, "the frame spans every channel"
        assert strategy.layers == 3

    def test_the_widget_and_the_reader_quote_the_same_numbers(self, qtbot, monkeypatch) -> None:
        """One function behind both, so the two cannot drift apart.

        Against the SELECTION, not against the defaults: on a fixture with no P
        axis both sides silently mean one position, and the forwarding goes
        unexercised.
        """
        from napari_nd2_loader._core import lazy_costs

        widget = _widget(qtbot, monkeypatch, np.zeros((4, 3, 4, 16, 16), np.uint16), axes=("P", "C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_positions(True)

        expected = lazy_costs(
            widget._sizes,
            widget._axes,
            widget._dtype,
            widget._dask_chunk,
            positions=4,
            channels=3,
        )
        assert widget._lazy_costs() == expected
        assert expected != lazy_costs(widget._sizes, widget._axes, widget._dtype, widget._dask_chunk), (
            "with four positions the defaults must not accidentally agree"
        )

    def test_the_reader_and_the_widget_agree_on_a_multi_position_file(self, qtbot, monkeypatch) -> None:
        """_core.resolve_strategy forwards the selection into its arithmetic.

        Nothing else witnesses that: the widget builds its own Strategy from
        _lazy_costs, and the reader legitimately passes positions=1, so pinning
        positions=1 inside resolve_strategy would leave the suite green.
        """
        from napari_nd2_loader._core import FileFacts, resolve_strategy

        facts = FileFacts(
            path="/data/f.nd2",
            sizes={"P": 4, "C": 3, "Z": 4, "Y": 16, "X": 16},
            axes=["P", "C", "Z", "Y", "X"],
            dtype=np.dtype(np.uint16),
            voxel_um={"Z": 1.0, "Y": 1.0, "X": 1.0},
            channel_names=["a", "b", "c"],
            position_names=["p0", "p1", "p2", "p3"],
            is_rgb=False,
            is_legacy=False,
            dask_chunk=None,
        )

        one = resolve_strategy(facts, positions=1, channels=3, free_bytes=1 << 40)
        four = resolve_strategy(facts, positions=4, channels=3, free_bytes=1 << 40)

        assert four.layers == 4 * one.layers
        assert four.eager_bytes == 4 * one.eager_bytes
        assert four.insert_bytes == 4 * one.insert_bytes, "insertion scales with positions"


class TestLiveFreeMemory:
    """The timer that keeps the Auto verdict honest while the widget is open."""

    def test_it_runs_while_shown_and_stops_when_hidden(self, qtbot, monkeypatch) -> None:
        """Closing stops it too, the same discipline as the viewer listeners:
        nothing outlives the widget."""
        widget = _widget(qtbot, monkeypatch)
        widget.show()
        assert widget._memory_timer.isActive() is True

        widget.hide()
        assert widget._memory_timer.isActive() is False

        widget.show()
        assert widget._memory_timer.isActive() is True

        widget.close()
        assert widget._memory_timer.isActive() is False

    def test_a_tick_refreshes_the_free_memory_figure(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)
        before = widget._strategy_label.text()

        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 999 * 1024**3)
        widget._on_memory_tick()

        assert widget._strategy_label.text() != before
        assert "999.0 GB free" in widget._strategy_label.text()

    def test_auto_only_flips_after_two_ticks_agree(self, qtbot, monkeypatch) -> None:
        """A selection sitting on the threshold must not flicker twice a second."""
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 32, 32), np.uint16))
        widget.set_path("f.nd2")
        assert widget._memory_auto_radio.isChecked() is True
        settled = widget._strategy_label.text()

        # Free memory collapses: the verdict should be virtual stack, but not on the first tick.
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        widget._on_memory_tick()
        assert widget._strategy_label.text() == settled, "one tick is not enough"

        widget._on_memory_tick()
        assert widget._strategy_label.text().startswith("Automatic will use a virtual stack")


class TestLayerUnits:
    """What napari is told the layers are measured in."""

    def _loaded(self, qtbot, monkeypatch):
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        widget.set_path("f.nd2")
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()
        return widget

    def test_microns_after_update(self, qtbot, monkeypatch) -> None:
        """Set through layer.units, not viewer.scale_bar.unit."""
        widget = self._loaded(qtbot, monkeypatch)
        assert widget.viewer.layers[0].units == ("pixel", "pixel", "pixel")

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()
        assert widget.viewer.layers[0].units == ("um", "um", "um")

    def test_a_hand_edited_layer_is_not_relabelled(self, qtbot, monkeypatch) -> None:
        """No unit can be stated for a layer that is no longer in its recorded mode.

        The group's other layers are still relabelled: they are where the record
        says they are. Only the edited one is left alone, because saying "pixel"
        over a scale of 0.5 would be the invention this refuses to make.
        """
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 8, 8), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._load_into_napari()

        first, second = widget.viewer.layers
        first.units = None
        second.units = None
        first.scale = (2.0, 0.5, 0.5)
        widget._update_layer_state_label()

        assert first.units is None, "no unit describes a scale nobody recorded"
        assert second.units == ("pixel", "pixel", "pixel")

    @pytest.mark.parametrize(
        ("version", "reads_layers"),
        [
            ("0.7.0", False),
            ("0.7.1", False),
            ("0.8.0", True),
            ("0.8.0rc1", True),
            ("0.9.0", True),
            ("1.0", True),
            # An unknown napari must never be the reason a deprecation warning fires.
            ("not-a-version", True),
        ],
    )
    def test_which_napari_needs_the_scale_bar_set_by_hand(self, monkeypatch, version, reads_layers) -> None:
        monkeypatch.setattr(widget_module.napari, "__version__", version)
        assert widget_module._scale_bar_reads_layer_units() is reads_layers

    @pytest.mark.parametrize(
        ("version", "after_um", "after_px"),
        [("0.7.0", "um", "pixel"), ("0.8.0", None, None)],
    )
    def test_napari_07_also_gets_the_scale_bar_unit(self, qtbot, monkeypatch, version, after_um, after_px) -> None:
        """0.7's scale bar reads only this. Layer.units leaves it unlabelled there,
        so without this the bar stays a bare number through a whole px -> µm -> px
        cycle. Setting it on 0.8 warns and has no effect, so there it is not set.
        """
        monkeypatch.setattr(widget_module.napari, "__version__", version)
        widget = self._loaded(qtbot, monkeypatch)

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()
        assert widget.viewer.scale_bar.unit == after_um

        widget._units_pixels_radio.setChecked(True)
        widget._update_into_napari()
        assert widget.viewer.scale_bar.unit == after_px

    def test_a_foreign_layer_is_not_relabelled(self, qtbot, monkeypatch) -> None:
        from ._fakes import FakeLayer

        widget = self._loaded(qtbot, monkeypatch)
        foreign = FakeLayer(np.zeros((4, 4), np.uint8), name="labels", scale=(1.0, 1.0))
        widget.viewer.layers.append(foreign)
        widget.viewer.layers.selection.add(foreign)

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert foreign.units is None


class TestThePanelOrder:
    """The single Units control sits inside How to load, above the button."""

    @staticmethod
    def _flat(widget):
        """Every widget under this one, in the order the layouts place them."""
        from qtpy.QtWidgets import QScrollArea

        found = []

        def walk(layout):
            if layout is None:
                return
            for index in range(layout.count()):
                item = layout.itemAt(index)
                child = item.widget()
                if child is not None:
                    found.append(child)
                    if isinstance(child, QScrollArea) and child.widget() is not None:
                        walk(child.widget().layout())
                    else:
                        walk(child.layout())
                else:
                    walk(item.layout())

        walk(widget.layout())
        return found

    def test_the_units_control_comes_before_the_button(self, qtbot, monkeypatch) -> None:
        """One walk: Memory -> Units -> state line -> annotation warning -> main button."""
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 8, 8), np.uint16))
        order = self._flat(widget)
        button_at = order.index(widget._update_button)
        units_at = order.index(widget._units_physical_radio)

        assert order.index(widget._memory_auto_radio) < units_at < order.index(widget._layer_state_label)
        assert order.index(widget._layer_state_label) < order.index(widget._annotation_warning) < button_at


class TestWhatInsertionActuallyCosts:
    """The insertion figure, one factor at a time.

    Three of them decide it: the frame is not divided by the channel count, the
    selection's positions multiply it, and what each layer KEEPS of a shared read
    counts as well. All three are facts about how napari and nd2 behave together,
    so all three are asserted rather than trusted to a docstring.

    The figure has two halves and they scale differently. The BLOCKS a press
    reads are flat in channels: 2 reads of the same two frame indices at every
    channel count from one to eight, on four real files. What each layer KEEPS is
    not: every per-channel layer is `np.take` of the shared block, so each read
    materialises that layer's own single-channel plane and dask's finalize keeps
    a second one, and both stay in napari's dask cache.
    """

    def _strategy(self, qtbot, monkeypatch, axes, shape, positions=None, channels=None):
        widget = _widget(qtbot, monkeypatch, np.zeros(shape, np.uint16), axes=axes)
        widget.set_path("f.nd2")
        widget._memory_lazy_radio.setChecked(True)
        if positions is not None:
            for index, box in enumerate(widget._position_checkboxes):
                box.setChecked(index in positions)
        if channels is not None:
            for index, box in enumerate(widget._channel_checkboxes):
                box.setChecked(index in channels)
        return widget, widget.resolve_strategy()

    @pytest.mark.parametrize("depth", [1, 2])
    def test_a_slider_that_cannot_leave_the_origin_also_reads_one(self, qtbot, monkeypatch, depth) -> None:
        """What counts is whether the slider can move, not whether the axis exists.

        napari snaps a new layer's sliders to the middle, and for an axis of
        length 1 or 2 the middle IS index 0, so the second request is the block
        just read and is served from cache. Against a block-counting dask array
        on a real ViewerModel: Z=1 and Z=2 read one block, Z=3 and Z=4 read two.
        The stand-in drops a size-1 Z, so depth 1 is also the file with no slider.
        """
        _w, strategy = self._strategy(qtbot, monkeypatch, ("Z", "Y", "X"), (depth, 16, 16))

        assert strategy.insert_bytes == strategy.plane_bytes * 2

    @pytest.mark.parametrize("depth", [3, 4])
    def test_a_slider_that_can_move_reads_two(self, qtbot, monkeypatch, depth) -> None:
        """napari slices once at the origin and once when the sliders snap.

        Two reads, and on a file with no C axis the block IS the layer's own
        plane, so there is no `np.take` and the layer keeps one copy per read
        rather than two. Two read plus two kept is four.
        """
        _w, strategy = self._strategy(qtbot, monkeypatch, ("Z", "Y", "X"), (depth, 16, 16))

        assert strategy.insert_bytes == strategy.plane_bytes * 4

    def test_it_scales_with_positions(self, qtbot, monkeypatch) -> None:
        """A second position is a different index into the chunk grid, so four
        positions of two channels read eight blocks rather than two."""
        _w, one = self._strategy(
            qtbot, monkeypatch, ("P", "C", "Z", "Y", "X"), (4, 2, 4, 16, 16), positions={0}, channels={0, 1}
        )
        _w2, four = self._strategy(
            qtbot,
            monkeypatch,
            ("P", "C", "Z", "Y", "X"),
            (4, 2, 4, 16, 16),
            positions={0, 1, 2, 3},
            channels={0, 1},
        )

        assert one.insert_bytes == one.plane_bytes * 6
        assert four.insert_bytes == one.insert_bytes * 4

    @pytest.mark.parametrize(
        ("axes", "shape"),
        [
            (("P", "C", "Z", "Y", "X"), (4, 2, 4, 16, 16)),
            # Three channels tell `plane // in_file` apart from a hardcoded halving.
            (("C", "Z", "Y", "X"), (3, 4, 16, 16)),
        ],
    )
    def test_what_each_layer_keeps_scales_with_the_channel_count(self, qtbot, monkeypatch, axes, shape) -> None:
        """The other half of the figure, which the blocks read do not cover.

        Every per-channel layer is `np.take` of the shared block, so each read
        materialises that layer's own single-channel plane and dask's finalize
        keeps a second one. Both land in napari's dask cache and stay there. On
        four real files across three plane sizes the slope is 4.031, 4.033, 4.033
        and 4.081 single-channel planes per extra channel.

        The read half is asserted here too, isolated by taking the whole figure
        and subtracting what the layers keep: the blocks share chunk keys, so
        napari's own cache serves all but the first, and what is left is the same
        at every channel count.
        """
        in_file = shape[axes.index("C")]
        positions = {0} if "P" in axes else None
        _w, one = self._strategy(qtbot, monkeypatch, axes, shape, positions=positions, channels={0})
        _w2, every = self._strategy(qtbot, monkeypatch, axes, shape, positions=positions, channels=set(range(in_file)))

        assert one.layers == 1 and every.layers == in_file
        assert every.insert_bytes > one.insert_bytes, "the figure the gate compares has to move"
        # Two copies per read of one channel's share of the block, over two
        # reads: each extra channel costs one more layer's keep.
        kept_per_layer = (one.plane_bytes // in_file) * 2 * 2
        assert every.insert_bytes - one.insert_bytes == kept_per_layer * (in_file - 1)
        # With the keeps subtracted, the read is flat in channels.
        assert every.insert_bytes - every.layers * kept_per_layer == one.insert_bytes - one.layers * kept_per_layer

    def test_nothing_ticked_reads_nothing(self, qtbot, monkeypatch) -> None:
        """A load that produces no layers costs nothing to insert."""
        _w, strategy = self._strategy(
            qtbot, monkeypatch, ("P", "C", "Z", "Y", "X"), (4, 2, 4, 16, 16), positions={0, 1}, channels=set()
        )

        assert strategy.layers == 0
        assert strategy.insert_bytes == 0


class TestChannelLabelsAreDecidedByTheWholeSourceList:
    """Which channel a layer came from is in its name, not in its place.

    A file is free to give several channels the same name. napari's own uniquifier
    numbers duplicates in the order they were ADDED, which is descending here, and
    loading a different subset would then give the same channel a different number.
    """

    def test_a_name_the_file_uses_once_is_left_exactly_as_it_is(self) -> None:
        assert channel_labels(["GFP", "RFP", "DAPI"]) == ["GFP", "RFP", "DAPI"]

    def test_a_repeated_name_carries_its_source_index(self) -> None:
        assert channel_labels(["Blank", "cy5", "Blank", "mCherry", "GFP", "Blank", "DAPI", "Blank"]) == [
            "Blank [C0]",
            "cy5",
            "Blank [C2]",
            "mCherry",
            "GFP",
            "Blank [C5]",
            "DAPI",
            "Blank [C7]",
        ]

    def test_an_unnamed_channel_falls_back_to_its_index(self) -> None:
        assert channel_labels(["", "GFP", None]) == ["ch0", "GFP", "ch2"]

    @pytest.mark.parametrize(
        "names",
        [
            ["Blank", "Blank", "Blank [C0]"],
            ["", "ch0", "ch0"],
            ["a", "a", "a [C0]", "a [C1]"],
            ["Blank"] * 6,
        ],
    )
    def test_every_label_is_distinct_so_napari_never_has_to_number_one(self, names) -> None:
        """A file may name a channel exactly what the rule produces for another.

        One pass would then give that label twice, napari's uniquifier fires
        after all, and the bracket names the wrong source channel, which is worse
        than a suffix claiming nothing.
        """
        labels = channel_labels(names)

        assert len(set(labels)) == len(labels), labels
        assert len(labels) == len(names)


class TestTheLayerNameAndThePanelAgree:
    def _panel(self, qtbot, monkeypatch, names):
        data = np.zeros((len(names), 2, 6, 6), np.uint16)
        widget = _widget(qtbot, monkeypatch, data, axes=("C", "Z", "Y", "X"), channel_names=names)
        widget.set_path("f.nd2")
        widget._notify = lambda _message: None
        widget._confirm_update_peak = lambda _plan: True
        widget._confirm_eager_over_budget = lambda: True
        return widget

    def test_the_checkboxes_read_what_the_layers_will_be_called(self, qtbot, monkeypatch) -> None:
        """The boxes carry the same source index the layer names will."""
        widget = self._panel(qtbot, monkeypatch, ("Blank", "GFP", "Blank"))

        assert [box.text() for box in widget._channel_checkboxes] == ["Blank [C0]", "GFP", "Blank [C2]"]

    def test_a_load_of_one_of_two_blanks_still_names_it_by_its_source_index(self, qtbot, monkeypatch) -> None:
        widget = self._panel(qtbot, monkeypatch, ("Blank", "GFP", "Blank"))
        widget._memory_eager_radio.setChecked(True)
        for index, box in enumerate(widget._channel_checkboxes):
            box.setChecked(index == 2)

        widget._update_into_napari()

        assert [layer.name for layer in widget.viewer.layers] == ["f_Blank [C2]"]
        # The bracket is the layer's; the record keeps the name the file wrote.
        record = widget.viewer.layers[0].metadata[METADATA_KEY]
        assert (record["channel_index"], record["channel_name"]) == (2, "Blank")

    def test_a_hand_renamed_layer_is_never_renamed_back(self, qtbot, monkeypatch) -> None:
        """Update swaps the array in a layer it keeps. It does not touch the name."""
        widget = self._panel(qtbot, monkeypatch, ("Blank", "GFP", "Blank"))
        widget._memory_eager_radio.setChecked(True)
        for box in widget._channel_checkboxes:
            box.setChecked(True)
        widget._update_into_napari()
        renamed = widget.viewer.layers[0]
        renamed.name = "a name the user chose"

        widget._resample_iso_radio.setChecked(True)
        widget._update_into_napari()

        assert renamed in list(widget.viewer.layers)
        assert renamed.name == "a name the user chose"


class TestWhatTheDropDefaultSaysItLeftOut:
    """The sentence may not make a claim about the FILE that the rule cannot make.

    "Those names read as configured and not acquired" would be a statement about
    whether an acquisition happened. The rule reads names and never opens a
    plane, and on the ten-position file this project measures against, all four
    channels named Blank hold real data: no zero pixel anywhere, and the one at
    index 7 is as spatially structured as cy5.
    """

    def _said(self, qtbot, monkeypatch, names, skipped):
        data = np.zeros((len(names), 2, 6, 6), np.uint16)
        widget = _widget(qtbot, monkeypatch, data, axes=("C", "Z", "Y", "X"), channel_names=names)
        widget.set_path("f.nd2")
        notes: list[str] = []
        widget._notify = notes.append
        widget._say_which_channels_were_skipped({"skipped_channels": list(skipped)})
        return notes

    def test_it_says_nothing_when_nothing_was_skipped(self, qtbot, monkeypatch) -> None:
        assert self._said(qtbot, monkeypatch, ("GFP", "RFP"), []) == []

    def test_it_never_says_the_channels_were_not_acquired(self, qtbot, monkeypatch) -> None:
        """What it says instead: which indices, and that they are still there."""
        notes = self._said(qtbot, monkeypatch, ("Blank", "cy5", "Blank", "GFP"), [0, 2])

        assert notes
        assert "acquired" not in notes[0], notes[0]
        assert "reads names and never pixels" in notes[0], notes[0]
        assert "'Blank' at C0 and C2" in notes[0], notes[0]
        assert "still in the channel list below, unticked" in notes[0], notes[0]
        assert "drop default" in notes[0], notes[0]

    def test_each_name_carries_its_own_indices(self, qtbot, monkeypatch) -> None:
        """Listing every index at the end pairs the first name with the first index.

        'Empty' is at C0 and C5 and the unnamed channel is at C2. A sentence
        reading "'Empty' x2, unnamed, at indices 0, 2 and 5" says the opposite,
        and says it in the voice of a measurement.
        """
        notes = self._said(qtbot, monkeypatch, ("Empty", "cy5", "", "GFP", "DAPI", "Empty"), [0, 2, 5])

        assert "'Empty' at C0 and C5" in notes[0], notes[0]
        assert "unnamed at C2" in notes[0], notes[0]

    def test_the_sentence_names_the_rule_the_default_actually_applies(self, qtbot, monkeypatch) -> None:
        """The sentence names the words the rule matches on, and no others.

        This is what a user reads after dragging an ND2 into napari. Naming
        Background, Empty or None here would send a user looking for those
        channels in the unticked list, where they are not: they are loaded.
        """
        notes = self._said(qtbot, monkeypatch, ("Blank", "Background", "GFP", "Black", "Blackout"), [0, 3])

        assert "whole name is blank or black" in notes[0], notes[0]
        for gone in ("empty, background or none", "background or none"):
            assert gone not in notes[0].lower(), notes[0]
        assert "Background, Empty, None and Blackout are ordinary names and are loaded" in notes[0], notes[0]

    def test_one_skipped_channel_reads_as_one(self, qtbot, monkeypatch) -> None:
        notes = self._said(qtbot, monkeypatch, ("Blank", "GFP"), [0])

        assert notes[0].startswith("1 of 2 channels was not loaded by the drop default: 'Blank' at C0."), notes[0]
        assert "It is still in the channel list" in notes[0], notes[0]
        assert "press Update to load it." in notes[0], notes[0]


class TestTheJoiner:
    @pytest.mark.parametrize(
        ("items", "expected"),
        [([], ""), (["a"], "a"), (["a", "b"], "a and b"), (["a", "b", "c"], "a, b and c")],
    )
    def test_it_reads_as_a_sentence(self, items, expected) -> None:
        assert _joined(items) == expected


class TestWhenTheResamplingGroupIsLive:
    """It follows the RESOLVED mode, with one exception that has to be there.

    Under Auto the controls stay live even while Auto is resolving lazy, because
    asking for a resample is how a user tells Auto that this load has to be
    eager, and a control that cannot be pressed cannot say that.
    """

    def test_a_file_that_cannot_be_read_lazily_can_still_resample(self, qtbot, monkeypatch) -> None:
        """The resolved mode is eager whatever the Lazy radio says, and eager resamples."""
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        widget._memory_lazy_radio.setChecked(True)
        assert widget._resample_box.isEnabled() is False

        widget._lazy_failure = "to_dask raised"
        widget._update_result_shape_labels()

        assert widget.resolve_strategy().mode == "eager"
        assert widget._resample_box.isEnabled() is True

    def test_auto_resolving_lazy_still_leaves_them_live(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: 1)
        assert widget.resolve_strategy().mode == "lazy"

        assert widget._resample_box.isEnabled() is True

    def test_lazy_outright_is_the_one_that_refuses(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch)
        widget.set_path("f.nd2")

        widget._memory_lazy_radio.setChecked(True)

        assert widget._resample_box.isEnabled() is False
        assert widget._resample_box.toolTip() == "Resizing needs the stack in memory."
        assert "not resized" in widget._result_shape_label.text(), "the shape line says so as well"


class TestUILanguageAndControls:
    """Collapsed Advanced section, Load/Update button and plain-language labels."""

    def test_advanced_resize_starts_collapsed_and_toggles(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((4, 16, 16), np.uint16))
        assert widget._resample_box.toggle_button.text() == "Advanced: resize the image"
        assert widget._resample_box.is_expanded() is False
        assert widget._resample_box._content.isHidden() is True
        assert "2D or as a 3D maximum projection" in widget._resample_note_label.text()

        widget._resample_box.set_expanded(True)
        assert widget._resample_box.is_expanded() is True
        assert widget._resample_box._content.isHidden() is False

    def test_main_button_switches_between_load_and_update(self, qtbot, monkeypatch) -> None:
        """Browse -> Load -> after load -> Update -> after deleting layers -> Load."""
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 8, 8), np.uint16), axes=("C", "Z", "Y", "X"))
        assert widget._update_button.text() == "Load"

        widget.set_path("f.nd2")
        assert widget._update_button.text() == "Load"
        assert widget._update_button.isEnabled() is True

        widget._update_into_napari()
        assert widget._update_button.text() == "Update"

        for layer in list(widget.viewer.layers):
            widget.viewer.layers.remove(layer)
        widget._refresh_update_button()
        assert widget._update_button.text() == "Load"

    def test_confirmed_labels_have_no_developer_jargon(self, qtbot, monkeypatch) -> None:
        widget = _widget(qtbot, monkeypatch, np.zeros((2, 4, 8, 8), np.uint16), axes=("C", "Z", "Y", "X"))
        widget.set_path("f.nd2")
        assert widget._memory_auto_radio.text() == "Automatic"
        assert widget._memory_lazy_radio.text() == "Use virtual stack"
        assert widget._memory_eager_radio.text() == "Load into memory"
        assert widget._units_pixels_radio.text() == "Pixels"
        assert widget._units_physical_radio.text() == "Calibrated (µm)"
        assert widget._untick_blank_button.text() == "Untick Black"
        assert widget._resample_off_radio.text() == "Off"
        assert widget._resample_iso_radio.text() == "Isotropic"
        assert widget._resample_custom_radio.text() == "Custom size"
        # No developer vocabulary in visible text lines.
        visible_text = "\n".join(
            [
                widget._axes_label.text(),
                widget._voxel_label.text(),
                widget._strategy_label.text(),
                widget._units_label.text(),
                widget._result_shape_label.text(),
                widget._summary_label.text(),
            ]
        )
        for forbidden in ("Lazy (Dask)", "Eager", "MiB", "GiB", "scale 1", "coordinate mode", "uint16"):
            assert forbidden not in visible_text, f"found {forbidden!r} in:\n{visible_text}"
