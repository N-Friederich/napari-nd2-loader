from __future__ import annotations

import contextlib
from typing import Any, NamedTuple
from pathlib import Path
from functools import partial
from itertools import pairwise
from dataclasses import replace

import nd2
import numpy as np
import napari
import dask.array as da
from qtpy.QtGui import QFontMetrics
from qtpy.QtCore import Qt, QSize, QTimer, QSignalBlocker
from scipy.ndimage import zoom
from qtpy.QtWidgets import (
    QLabel,
    QStyle,
    QWidget,
    QSpinBox,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QLineEdit,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QApplication,
    QButtonGroup,
    QRadioButton,
)
from napari.utils.notifications import show_info

from ._core import (
    LAZY_KWARGS,
    _LEGACY_HINT,
    _SPATIAL_AXES,
    _ANNOTATION_KINDS,
    _ALL_BLANK_LOADS_EVERY_CHANNEL,
    Strategy,
    SourceChangedError,
    LazyUnavailableError,
    logger,
    lazy_costs,
    stamp_file,
    _suppressed,
    update_peak,
    format_bytes,
    guard_blocks,
    _format_voxel,
    _scaled_voxel,
    absolute_path,
    channel_labels,
    check_unchanged,
    _uncalibrated_axes,
    _safe_channel_names,
    _describe_file_error,
    _safe_position_names,
    _safe_voxel_sizes_um,
    imagecodecs_available,
    _dtype_from_attributes,
    _blank_channel_indices_from_names,
)
from ._files import (
    Recipe,
    FileList,
    FileEntry,
    Selection,
    UpdatePlan,
    DesiredState,
    is_lazy,
    for_viewer,
    load_order,
    plan_update,
    insertion_index,
    normalise_resample,
)
from ._utils import (
    degenerate_axes,
    estimate_nbytes,
    shape_after_zoom,
    available_ram_bytes,
    max_3d_texture_size,
    centre_to_centre_factors,
)
from ._registry import METADATA_KEY, LayerRecord, registry, new_load_id
from ._settings import get_settings


def _unproxied(obj):
    """The object itself, never a proxy standing in front of it.

    napari builds a plugin dock widget with ``PublicOnlyProxy(viewer)``, a ``wrapt``
    proxy that wraps the value coming out of a CALL but leaves ITERATION alone
    (napari 0.7.0): ``proxy.add_image(...)`` is a proxy and is not
    ``viewer.layers[-1]``, while ``list(proxy.layers)[0] is viewer.layers[0]``.

    This plugin decides ownership by ``is``, so a wrapped layer is never recognised as
    its own. Unwrapped once here rather than at each ``add_image``, because
    ``viewer.layers[i]`` and ``selection.active`` come back wrapped too. napari's own
    ``PublicOnlyProxy.__setattr__`` unwraps for the same reason, citing napari issue
    #5767, "equality checks fail when objects are PublicOnlyProxies".

    Anything that is not a proxy is returned as it is.
    """
    return getattr(obj, "__wrapped__", obj)


def _strategy_of(layer) -> str:
    """What a layer IS, not what the press set out to make it.

    Preparation can fall back to an eager read after a lazy one fails, so the mode
    resolved before it started is not the mode that was built. A recipe that records
    the wrong one is a difference that keeps a layer for ever.
    """
    return "lazy" if is_lazy(layer) else "eager"


def _joined(items) -> str:
    """``a``, ``a and b``, ``a, b and c``. For a list read out loud in a sentence.

    Commas alone leave the reader counting, and "a, b, c" beside a second list in
    the same sentence reads as one list of six.
    """
    parts = list(items)
    if len(parts) < 2:
        return parts[0] if parts else ""
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def _layer_kind(layer) -> str:
    """Napari's own name for a layer type, falling back to the class name."""
    kind = getattr(layer, "_type_string", None)
    return str(kind) if kind else type(layer).__name__.lower()


def _elide_middle(metrics: QFontMetrics, text: str, budget: int) -> str:
    """Shorten a name from the middle, keeping both ends readable.

    The middle, because the start says which acquisition and the end says which
    position and channel. Cutting either one off loses the half that tells two
    layers apart.

    Written out rather than left to ``QFontMetrics.elidedText``, which marks the cut
    with a single-character ellipsis. Three dots is the house rule and survives being
    copied out of the panel into plain text.
    """
    if metrics.horizontalAdvance(text) <= budget:
        return text
    keep = len(text)
    while keep > 8:
        keep -= 1
        head, tail = (keep + 1) // 2, keep // 2
        candidate = f"{text[:head]}...{text[-tail:]}"
        if metrics.horizontalAdvance(candidate) <= budget:
            return candidate
    return text[:8] + "..."


class _ElidingButton(QPushButton):
    """A button that shows as much of its name as the width it is given allows.

    The file rows are the one place a string the user supplied sits in the panel's own
    layout rather than inside a list, and a QPushButton demands its whole text as its
    minimum width, which widens the dock and cuts every other row off at the right
    edge (napari 0.7.0, 0.8.0, 0.9.0).

    So the button asks for eight characters, shows what fits at the width the layout
    gives it, and shows the whole name as soon as the dock is wide enough for it. The
    full name is always in the tooltip.
    """

    #: What the button asks for as its minimum, in characters of its own font.
    MIN_CHARACTERS = 8

    def __init__(self, full_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = full_text
        # Preferred, not a push button's default of Minimum: a layout takes a Minimum
        # widget's SIZE HINT as its floor and never consults minimumSizeHint, which
        # would leave the override below dead.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, self.sizePolicy().verticalPolicy())
        self.setText(full_text)
        # The frame and padding around the text, from Qt's own hint, so the elision
        # leaves room for exactly what the style draws.
        self._padding = max(0, super().sizeHint().width() - self.fontMetrics().horizontalAdvance(full_text))
        self.setText(_elide_middle(self.fontMetrics(), full_text, ND2ReaderWidget.ROW_NAME_BUDGET))

    def full_text(self) -> str:
        """The whole name, however much of it is on screen."""
        return self._full

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        floor = self._padding + self.fontMetrics().horizontalAdvance("M" * self.MIN_CHARACTERS)
        hint.setWidth(min(hint.width(), floor))
        return hint

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        hint.setWidth(self._padding + self.fontMetrics().horizontalAdvance(self._full))
        return hint

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.setText(_elide_middle(self.fontMetrics(), self._full, max(1, self.width() - self._padding)))


#: Colour for a warning line. Legible on both a dark and a light theme, because napari's
#: theme colours are not public API. Amber, not red: nothing here is an error.
_WARNING_COLOUR = "#d08b18"


class _WarningLine(QWidget):
    """An icon and a sentence, shown only when there is something to say.

    One class for every warning the panel raises, so they cannot drift into looking
    like unrelated things. Not a dialog and not dismissible: what it reports is a
    standing condition.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._icon = QLabel()
        pixmap = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning).pixmap(14, 14)
        self._icon.setPixmap(pixmap)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._text = QLabel()
        self._text.setWordWrap(True)
        self._text.setStyleSheet(f"color: {_WARNING_COLOUR};")
        row.addWidget(self._icon)
        row.addWidget(self._text, 1)
        self._message = ""
        self.setVisible(False)

    def show_message(self, message: str) -> None:
        """Say ``message``, or go away when it is empty."""
        self._message = message
        self._text.setText(message)
        self.setVisible(bool(message))

    def message(self) -> str:
        """What this line is currently saying, or ``""``.

        Its own record rather than ``isVisible()``: a widget inside a panel that has
        never been shown reports ``isVisible() == False`` whatever it was told, so Qt
        would answer "nothing" for every warning raised before the dock is opened.
        """
        return self._message


class _StaleUpdate(RuntimeError):
    """A newer Update started while this one was reading, so this one stops.

    Raised inside the commit rather than returned, so it unwinds through the same
    rollback every other failure does and cannot leave half an update behind.
    """


class _PairAlreadyLoaded(RuntimeError):
    """A live layer of this group already answers to the pair about to be inserted.

    Checked in the one place a second layer for a pair could ever be created, and at
    the last moment before it is, so a difference computed against state that has
    since moved cannot make a duplicate. The whole press is rolled back and the pair
    is named out loud rather than absorbed: a duplicate is a defect in this plugin's
    own bookkeeping.
    """

    def __init__(self, pair: tuple[int, int], name: str) -> None:
        super().__init__(
            f"position {pair[0]}, channel {pair[1]} is already loaded as '{name}', so a second layer "
            "for it was not added. This is a defect in this plugin's bookkeeping, not something you "
            "did. Nothing was changed. Please report the sequence of presses that reached it."
        )
        self.pair = pair


class _CoordinateChangeFailed(RuntimeError):
    """A coordinate change failed part way and every layer was put back.

    Raised only by ``_apply_coordinate_mode``, and only after its own rollback has
    run, so by the time a caller sees this the group is exactly as it was. Both doors
    catch it and neither lets it reach the slot boundary, because the boundary phrases
    what it catches as a file read failure and this press read no file.

    It carries the layer and the direction rather than only the cause, because "which
    layer, and which way was it going" is what a user can act on.
    """

    def __init__(self, layer_name: str, physical: bool, cause: BaseException) -> None:
        self.layer_name = layer_name
        self.physical = physical
        self.cause = cause
        self.mode_name = "µm" if physical else "pixel coordinates"
        super().__init__(f"{layer_name}: {type(cause).__name__}: {cause}")

    def sentence(self, group_name: str) -> str:
        """The one wording both doors use, so they cannot drift into two."""
        return (
            f"Switching {group_name} to {self.mode_name} failed on '{self.layer_name}': "
            f"{type(self.cause).__name__}: {self.cause}. The coordinate mode is applied to the whole "
            "file at once, so the layers that had already moved were put back and the group is as it "
            "was."
        )


class _PlannedLayer(NamedTuple):
    """One layer a Load intends to add, built before anything is added.

    Preparing the whole selection first is what makes a load one act rather than
    fifteen: everything expensive or fallible -- reading, computing, resampling,
    working out the scale -- happens while the viewer is still untouched.
    """

    data: Any
    name: str
    scale: tuple[float, ...]
    axis_labels: tuple[str, ...]
    rgb: bool
    physical_scale: tuple[float | None, ...]
    #: Which ND2 position and channel this layer came from, for the per-layer record.
    #: Description only, so a script can see where a layer originated.
    position_index: int
    channel_index: int


class LoadGroup(NamedTuple):
    """The layers one Load produced, resolved from the viewer's selection.

    The units control acts on a whole group rather than on the selection, because a
    file loaded as fifteen layers is one overlay: flipping four of them to microns and
    leaving eleven in pixels moves them apart on screen, which is a broken picture
    rather than a choice anyone made deliberately.
    """

    status: str
    """``"ok"``, ``"foreign"`` when the selection holds only layers this plugin
    did not load, or ``"empty"`` when there is nothing of ours to describe."""
    layers: list
    """Every layer of the resolved group still present in the viewer."""
    name: str
    """The file the group came from, for the state line."""


def _scale_bar_reads_layer_units() -> bool:
    """Whether this napari computes the scale bar from ``layer.units``.

    0.8.0 does, and deprecated ``viewer.scale_bar.unit`` in the same release:
    both the getter and the setter warn there and the value has no effect.

    0.7.x does not. Its scale bar overlay reads ``viewer.scale_bar.unit`` and nothing
    else, so setting ``layer.units`` alone leaves the bar unlabelled.

    An unparseable version is treated as modern, so an unknown napari is never the
    reason a deprecation warning is raised.
    """
    try:
        major, minor = (int(part) for part in napari.__version__.split(".")[:2])
    except (ValueError, AttributeError, TypeError):
        return True
    return (major, minor) >= (0, 8)


def _group_source_name(layers: list) -> str:
    """The file a group came from, for the state line.

    Read from the per-layer record rather than from the layer name, which the user is
    free to rename. Falls back to the plain phrase when no layer carries a path.
    """
    for layer in layers:
        record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
        if isinstance(record, dict) and record.get("source_path"):
            return Path(str(record["source_path"])).name
    return "This load"


class ND2ReaderWidget(QWidget):
    """Dock widget for interactive ND2 loading and preprocessing in napari.

    The widget provides metadata inspection, channel and position selection, optional
    resampling, a RAM-aware loading strategy, and lazy-to-eager 3D transition support
    through viewer hooks.
    """

    def __init__(self, napari_viewer) -> None:
        """Store the viewer, create the 2D/3D viewer hooks, and build the UI."""
        super().__init__()
        self.viewer = _unproxied(napari_viewer)
        self._build()

    def _build(self) -> None:
        """Everything after the hook is connected, so a failure can unwind it."""
        self._sizes: dict[str, int] = {}
        self._dtype = np.dtype(np.uint16)
        self._axes: list[str] = []
        self._path: str = ""
        self._voxel_um: dict[str, float | None] = {"Z": None, "Y": None, "X": None}
        self._dask_chunk: tuple[int, ...] | None = None
        #: What the file looked like when its metadata was read. Every later open is
        #: checked against it, so a file replaced at the same path between Browse and
        #: Load cannot be loaded under the earlier file's description.
        self._stamp = None
        #: nd2's own verdict on whether this file carries colour components.
        self._file_is_rgb = False
        #: Why this file cannot be read lazily, once a to_dask() has raised.
        #: Cleared for every new file, because it is a fact about one file.
        self._lazy_failure = ""
        # Free memory moves while the widget is open, so the Auto verdict has to move
        # with it. Parented to the widget, started on show, stopped on hide and close.
        self._memory_timer = QTimer(self)
        self._memory_timer.setInterval(1500)
        self._memory_timer.timeout.connect(self._on_memory_tick)
        # Auto's verdict only changes after two consecutive ticks agree, so a selection
        # sitting on the threshold does not flicker between lazy and eager.
        self._pending_auto_mode: str | None = None
        self._channel_names: list[str] = []
        self._position_names: list[str] = []
        self._volume_note_shown = False
        self._channel_checkboxes: list[QCheckBox] = []
        self._position_checkboxes: list[QCheckBox] = []

        # Declared before any control, because setting a radio's initial state fires
        # its toggled handler, which reaches straight into these.
        self._resample_box: QGroupBox | None = None
        self._update_button: QPushButton | None = None
        #: True while the panel is being filled in from an entry. Every handler that
        #: would act on a control change checks it, because rebuilding the tick lists
        #: creates NEW checkboxes and setChecked on a fresh one fires its handler
        #: however thoroughly the old ones were blocked.
        self._hydrating = False
        #: True while one Update is adding, swapping and removing. Both listeners on
        #: the viewer's layer list walk every layer, so they are run once at the end
        #: instead of N times for an update that adds N layers.
        self._batching = False
        self._file_rows_layout = QVBoxLayout()
        self._file_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._file_rows_layout.setSpacing(2)
        self._channels_scroll: QScrollArea | None = None
        self._positions_scroll: QScrollArea | None = None
        # Both sentinels before anything else, so the release below is safe to call at
        # any point of the build, including before the connects exist.
        self._selection_events = None
        self._layer_list_events = None

        self._file_edit = QLineEdit()
        self._axes_label = QLabel("-")
        self._axes_label.setWordWrap(True)
        self._voxel_label = QLabel("-")
        self._voxel_label.setWordWrap(True)

        # Settings belong to this widget's viewer, so a second viewer in the same
        # session starts from the shipped default rather than inheriting whatever this
        # one was last set to.
        self._settings = get_settings(self.viewer)

        # How to load: memory strategy. One explicit choice of three.
        self._memory_auto_radio = QRadioButton("Auto (recommended)")
        self._memory_lazy_radio = QRadioButton("Lazy (Dask)")
        self._memory_eager_radio = QRadioButton("Eager")
        self._memory_group = QButtonGroup(self)
        for button in (self._memory_auto_radio, self._memory_lazy_radio, self._memory_eager_radio):
            self._memory_group.addButton(button)
        self._memory_auto_radio.setChecked(True)
        self._strategy_label = QLabel("-")
        self._strategy_label.setWordWrap(True)

        # How to load: units. A load-time setting, kept apart from the buttons that
        # retag layers already in the viewer.
        self._units_pixels_radio = QRadioButton("Pixels")
        self._units_physical_radio = QRadioButton("Physical (µm)")
        self._units_group = QButtonGroup(self)
        for button in (self._units_pixels_radio, self._units_physical_radio):
            self._units_group.addButton(button)
        self._units_physical_radio.setChecked(self._settings.use_physical_scale)
        self._units_pixels_radio.setChecked(not self._settings.use_physical_scale)
        self._units_label = QLabel("-")
        self._units_label.setWordWrap(True)

        self._untick_blank_button = QPushButton("Untick blank")
        self._untick_blank_button.setToolTip(
            "Unticks channels whose WHOLE name is blank or black, compared\n"
            "without case, and channels the file did not name. Both are what\n"
            "acquisition software writes for a channel taken with no probe. It\n"
            "reads names and never pixels, so Nonesuch, Blackout, Background\n"
            "and Empty are ordinary names and are left ticked. It acts once,\n"
            "like All and None -- those channels already start unticked when a\n"
            "file is opened."
        )

        # Resampling: one feature, one group, three modes. Off by default -- napari
        # renders anisotropic volumes correctly once it is given a scale, so
        # interpolating Z slices that were never acquired buys nothing for viewing. It
        # is here for downstream tools that require cubic voxels.
        self._resample_off_radio = QRadioButton("Off")
        self._resample_iso_radio = QRadioButton("Isotropic voxels")
        self._resample_custom_radio = QRadioButton("Custom shape")
        self._resample_group = QButtonGroup(self)
        for button in (self._resample_off_radio, self._resample_iso_radio, self._resample_custom_radio):
            self._resample_group.addButton(button)
        self._resample_off_radio.setChecked(True)
        self._resample_iso_radio.setToolTip(
            "Interpolate the coarser spatial axes up until voxels are cubic.\n"
            "Needs a voxel size on every spatial axis, and can enlarge the data\n"
            "considerably: 2 um Z steps against 0.1 um pixels grow Z twentyfold."
        )

        self._interp_combo = QComboBox()
        self._interp_combo.addItems(["Nearest", "Linear", "Cubic"])
        self._interp_combo.setCurrentText("Linear")
        # Fixed, so the form's growing-fields policy leaves it at the width of its
        # longest entry rather than stretching a three-item combo across a wide dock.
        self._interp_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self._resample_warning_label = QLabel("")
        self._resample_warning_label.setWordWrap(True)

        self._result_shape_label = QLabel("-")
        self._result_shape_label.setWordWrap(True)
        self._summary_label = QLabel("-")
        self._summary_label.setWordWrap(True)

        self._keep_ratio_checkbox = QCheckBox("Keep ratio")
        self._keep_ratio_checkbox.setChecked(True)

        # A two-state control that shows the state and flips it. Deliberately not
        # exclusive: a mixed selection must be able to light neither, which an
        # exclusive group cannot express.
        self._unit_px_button = QPushButton("px")
        self._unit_um_button = QPushButton("µm")
        self._unit_group = QButtonGroup(self)
        self._unit_group.setExclusive(False)
        for button in (self._unit_px_button, self._unit_um_button):
            button.setCheckable(True)
            self._unit_group.addButton(button)
        self._unit_px_button.setToolTip("Set the selected layers to scale 1, for pixel-perfect labels.")
        self._unit_um_button.setToolTip("Set the selected layers to their stored physical voxel scale.")

        self._layer_state_label = QLabel("No layers selected.")
        self._layer_state_label.setWordWrap(True)

        # The line under Update, saying what it would do before it is pressed.
        self._update_preview_label = QLabel("-")
        self._update_preview_label.setWordWrap(True)

        # Standing conditions, not events. Both appear and disappear with the thing
        # they describe and neither can be clicked away.
        self._annotation_warning = _WarningLine(self)
        self._volume_warning = _WarningLine(self)

        self._target_z_spin = QSpinBox()
        self._target_y_spin = QSpinBox()
        self._target_x_spin = QSpinBox()
        for spin in [self._target_z_spin, self._target_y_spin, self._target_x_spin]:
            spin.setRange(1, 1_000_000)
            spin.setMaximumWidth(90)

        # Grids rather than single columns, and sized to their content up to
        # SHORT_LIST_LIMIT entries, so the common case has no scroll area inside the
        # widget's own scroll area.
        self._channels_layout = QGridLayout()
        self._channels_layout.setContentsMargins(0, 0, 0, 0)
        self._positions_layout = QGridLayout()
        self._positions_layout.setContentsMargins(0, 0, 0, 0)
        self._build_ui()
        # The floor only. The real minimum is `minimumSizeHint`, read live, because a
        # width measured here is measured under the wrong font: the panel is not yet
        # inside napari's window and napari's stylesheet is not yet applied to it.
        self.setMinimumWidth(self.PANEL_MIN_WIDTH)
        self._connect_signals()

        # The state line for the retroactive buttons follows the viewer's selection, so
        # it needs a listener -- released in closeEvent, or every open/close cycle
        # leaves one behind. The catches below are narrow on purpose: a viewer whose
        # selection has no connectable events raises AttributeError, one whose
        # signature disagrees raises TypeError, and anything else is a defect worth
        # surfacing.
        # Everything from here on touches the viewer, which outlives this widget.
        # closeEvent is the only other thing that lets go, and it cannot run for a
        # widget nobody was ever handed, so a build that raises past this point
        # releases what it managed to take and re-raises with its traceback intact.
        try:
            try:
                self._selection_events = self.viewer.layers.selection.events
                self._selection_events.connect(self._update_layer_state_label)
            except (AttributeError, TypeError) as exc:
                self._selection_events = None
                _suppressed("follow the viewer's layer selection, so the state line will not refresh", exc)

            # The annotation warning is about which layers exist, not about which are
            # selected, so it needs the list's own events. Both directions: a warning
            # that appears when a Points layer arrives and stays after it is deleted
            # describes a viewer nobody is looking at.
            try:
                self._layer_list_events = self.viewer.layers.events
                self._layer_list_events.inserted.connect(self._refresh_annotation_warning)
                self._layer_list_events.removed.connect(self._refresh_annotation_warning)
                # And what Update would do, because deleting a layer by hand changes
                # that and nothing else tells the panel. Through the same batching, so
                # one update refreshes once.
                self._layer_list_events.inserted.connect(self._refresh_update_button)
                self._layer_list_events.removed.connect(self._refresh_update_button)
            except (AttributeError, TypeError) as exc:
                # Let go before forgetting. The two connects are separate calls, so the
                # first can succeed and the second raise; nulling the sentinel first
                # would leave `inserted` connected with nothing able to release it.
                self._release_viewer_listeners()
                _suppressed("follow the viewer's layer list, so the annotation warning will not refresh", exc)

            self._update_layer_state_label()
            self._refresh_annotation_warning()
            # Built from the viewer, so a dock closed and reopened finds its files.
            self._rebuild_file_rows()
            # A fresh panel greys Update and says why under it, which is what every
            # other blocked state of this panel does.
            self._refresh_update_button()
        except BaseException:
            self._release_viewer_listeners()
            raise

    def _connect_signals(self) -> None:
        """Wire every control, once the whole UI exists.

        Deliberately after construction. Setting a radio's initial state fires its
        handler, and those handlers write labels and read group boxes, so connecting as
        each control is built means the first signal arrives before its own targets
        exist.
        """
        # `toggled`, filtered by the handler to the radio that became checked: in an
        # exclusive group one click toggles two buttons, and the untick arrives first
        # with NO radio checked.
        for button in (self._memory_auto_radio, self._memory_lazy_radio, self._memory_eager_radio):
            button.toggled.connect(self._on_strategy_inputs_changed)
        self._file_edit.returnPressed.connect(self._open_typed_path)
        self._units_physical_radio.toggled.connect(self._on_physical_scale_changed)
        self._untick_blank_button.clicked.connect(self._untick_blank_channels)
        for button in (self._resample_off_radio, self._resample_iso_radio, self._resample_custom_radio):
            button.toggled.connect(self._on_resample_mode_changed)
        self._interp_combo.currentIndexChanged.connect(self._update_result_shape_labels)
        for spin in (self._target_z_spin, self._target_y_spin, self._target_x_spin):
            spin.valueChanged.connect(self._on_manual_target_changed)
        self._unit_px_button.clicked.connect(lambda: self._apply_scale_to_group(physical=False))
        self._unit_um_button.clicked.connect(lambda: self._apply_scale_to_group(physical=True))

    def _build_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        inner_widget = QWidget()
        root = QVBoxLayout(inner_widget)
        # Kept, because the panel's own size hints are computed from them.
        self._scroll_area = scroll_area
        self._inner = inner_widget

        # The order is the order of the task: which file, what is in it, what to load,
        # how to load it, optionally resample, then one sentence saying what Load does.
        file_box = QGroupBox("File")
        file_layout = QVBoxLayout(file_box)
        path_row = QHBoxLayout()
        open_btn = QPushButton("Open")
        open_btn.setToolTip("Read the typed path and load it with the default selection.")
        open_btn.clicked.connect(self._open_typed_path)
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self._browse_file)
        path_row.addWidget(self._file_edit)
        path_row.addWidget(open_btn)
        path_row.addWidget(browse_btn)
        file_layout.addLayout(path_row)
        # One row per open ND2, under the field that opens them. The list belongs to
        # the viewer rather than to this widget, so closing and reopening the dock
        # finds the same files again.
        file_layout.addLayout(self._file_rows_layout)
        root.addWidget(file_box)

        meta_box = QGroupBox("What is in it")
        meta_form = QFormLayout(meta_box)
        # The two fields are word-wrapped labels. On macOS a QFormLayout keeps its
        # fields at their size hint by default, and the hint of a wrapped label is the
        # width it last wrapped at, so widening the dock leaves both narrow and one
        # line tall with the rest cut off (napari 0.7.0, 0.8.0, 0.9.0). Letting the
        # fields grow gives the label the row's width, and the row its height.
        meta_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        meta_form.addRow("Axes:", self._axes_label)
        meta_form.addRow("Voxel size:", self._voxel_label)
        root.addWidget(meta_box)

        select_box = QGroupBox("What to load")
        select_layout = QVBoxLayout(select_box)

        # Three buttons on their own row rather than beside the heading: side by side
        # they set a minimum width the dock does not have.
        select_layout.addWidget(QLabel("Channels"))
        ch_header = QHBoxLayout()
        ch_all_btn = QPushButton("All")
        ch_all_btn.clicked.connect(lambda: self._set_all_channels(True))
        ch_none_btn = QPushButton("None")
        ch_none_btn.clicked.connect(lambda: self._set_all_channels(False))
        ch_header.addWidget(ch_all_btn)
        ch_header.addWidget(ch_none_btn)
        ch_header.addWidget(self._untick_blank_button)
        select_layout.addLayout(ch_header)
        self._channels_scroll = self._make_list_area(self._channels_layout)
        select_layout.addWidget(self._channels_scroll)

        pos_header = QHBoxLayout()
        pos_header.addWidget(QLabel("Positions"))
        pos_header.addStretch(1)
        pos_all_btn = QPushButton("All")
        pos_all_btn.clicked.connect(lambda: self._set_all_positions(True))
        pos_none_btn = QPushButton("None")
        pos_none_btn.clicked.connect(lambda: self._set_all_positions(False))
        pos_header.addWidget(pos_all_btn)
        pos_header.addWidget(pos_none_btn)
        select_layout.addLayout(pos_header)
        self._positions_scroll = self._make_list_area(self._positions_layout)
        select_layout.addWidget(self._positions_scroll)
        root.addWidget(select_box)

        # Radio groups stack rather than sit in a row: a napari dock is often only
        # about 300 px wide, and a row of three that does not fit is clipped, not
        # wrapped.
        how_box = QGroupBox("How to load")
        how_layout = QVBoxLayout(how_box)
        how_layout.addWidget(QLabel("Memory"))
        for button in (self._memory_auto_radio, self._memory_lazy_radio, self._memory_eager_radio):
            how_layout.addWidget(button)
        how_layout.addWidget(self._strategy_label)
        how_layout.addSpacing(6)
        how_layout.addWidget(QLabel("Units"))
        how_layout.addWidget(self._units_pixels_radio)
        how_layout.addWidget(self._units_physical_radio)
        how_layout.addWidget(self._units_label)
        root.addWidget(how_box)

        self._resample_box = QGroupBox("Resample on load")
        resample_layout = QVBoxLayout(self._resample_box)
        for button in (self._resample_off_radio, self._resample_iso_radio, self._resample_custom_radio):
            resample_layout.addWidget(button)
        resample_form = QFormLayout()
        # The same policy as the metadata form above, for the same reason: the result
        # line wraps. The spin boxes keep their maximum width.
        resample_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        resample_form.addRow("Interpolation:", self._interp_combo)
        # One target per row. Three side by side is more compact and does not fit
        # a 300 px dock, which is the width that matters.
        for caption, spin in (
            ("Target Z:", self._target_z_spin),
            ("Target Y:", self._target_y_spin),
            ("Target X:", self._target_x_spin),
        ):
            resample_form.addRow(caption, spin)
        resample_form.addRow("", self._keep_ratio_checkbox)
        resample_form.addRow("Result:", self._result_shape_label)
        resample_layout.addLayout(resample_form)
        root.addWidget(self._resample_box)

        # Display options for layers ALREADY in the viewer, above the Update button
        # rather than below it: underneath, px | µm reads as part of what the button is
        # about to do, when it has no bearing on the next load. The Units radios in
        # "How to load" are the ones that do.
        layers_box = QGroupBox("Already-loaded layers")
        layers_layout = QVBoxLayout(layers_box)
        # Above the control it is about, so it is read before the button is pressed.
        layers_layout.addWidget(self._annotation_warning)
        unit_row = QHBoxLayout()
        unit_row.addWidget(QLabel("Units"))
        unit_row.addWidget(self._unit_px_button)
        unit_row.addWidget(self._unit_um_button)
        unit_row.addStretch(1)
        layers_layout.addLayout(unit_row)
        layers_layout.addWidget(self._layer_state_label)
        root.addWidget(layers_box)

        root.addWidget(self._summary_label)
        root.addWidget(self._volume_warning)

        # Update rather than Load. It works as a difference: what is deselected goes,
        # what is newly selected arrives, and what is still selected is left completely
        # alone. Pressing it twice in a row does nothing the second time.
        self._update_button = QPushButton("Update")
        self._update_button.setToolTip(
            "Make the viewer match this selection. Layers that stay selected are\n"
            "not reloaded and not touched, so their contrast, colormap and\n"
            "position in the list survive."
        )
        self._update_button.clicked.connect(self._update_into_napari)
        root.addWidget(self._update_button)
        root.addWidget(self._update_preview_label)

        root.addWidget(self._resample_warning_label)

        # Explicit, so tabbing walks the task rather than the construction order. One
        # list, consecutive pairs: a control added or removed here cannot put the two
        # halves of a zip out of step.
        tab_order = [
            self._file_edit,
            open_btn,
            browse_btn,
            ch_all_btn,
            ch_none_btn,
            self._untick_blank_button,
            pos_all_btn,
            pos_none_btn,
            self._memory_auto_radio,
            self._memory_lazy_radio,
            self._memory_eager_radio,
            self._units_pixels_radio,
            self._units_physical_radio,
            self._resample_off_radio,
            self._resample_iso_radio,
            self._resample_custom_radio,
            self._interp_combo,
            self._target_z_spin,
            self._target_y_spin,
            self._target_x_spin,
            self._keep_ratio_checkbox,
            self._update_button,
            self._unit_px_button,
            self._unit_um_button,
        ]
        for earlier, later in pairwise(tab_order):
            QWidget.setTabOrder(earlier, later)

        scroll_area.setWidget(inner_widget)
        outer_layout.addWidget(scroll_area)

    #: A list this long or shorter is laid out in full. Beyond it the list gets its own
    #: scroll area. Two columns, so twelve entries cost six rows.
    SHORT_LIST_LIMIT = 12
    #: The narrowest the panel will ever ask to be. What it actually asks for is
    #: computed from its content in `_panel_width`. Nothing in the content may ask for
    #: more than a line's worth: a label that does widens the whole panel.
    PANEL_MIN_WIDTH = 269
    #: Grid geometry, used as the floor when the layout has no hint to give yet.
    LIST_COLUMNS = 2
    ROW_HEIGHT = 28

    def _make_list_area(self, layout: QGridLayout) -> QScrollArea:
        """Wrap a checkbox grid so it can size to its content or scroll."""
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        container = QWidget()
        container.setLayout(layout)
        area.setWidget(container)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        return area

    def _chrome_width(self) -> int:
        """What the panel adds around its content: scroll bar, frame, margins."""
        margins = self.layout().contentsMargins()
        return (
            self._scroll_area.verticalScrollBar().sizeHint().width()
            + 2 * self._scroll_area.frameWidth()
            + margins.left()
            + margins.right()
        )

    def _panel_width(self) -> int:
        """The width the panel asks the dock for: what its content needs, plus chrome.

        Computed from the live layout rather than written down, because the answer
        depends on the font and on what is loaded. The content is kept from asking for
        more than a line's worth -- the file row elides, the state line elides, every
        long sentence wraps -- so this is a stable number and not one a filename can
        move.
        """
        if getattr(self, "_scroll_area", None) is None or getattr(self, "_inner", None) is None:
            return self.PANEL_MIN_WIDTH
        return max(self.PANEL_MIN_WIDTH, self._inner.minimumSizeHint().width() + self._chrome_width())

    def _refresh_panel_size(self) -> None:
        """Tell the dock that what the panel needs has changed.

        The hints themselves are computed when read, so this only has to say that they
        are stale. No explicit minimum is written: Qt reads `minimumSizeHint` in its
        place, and an explicit one would freeze a measurement taken under whichever
        font happened to be current.
        """
        self.updateGeometry()

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        hint.setWidth(self._panel_width())
        return hint

    def sizeHint(self) -> QSize:
        """As wide as the content needs, and as tall as all of it.

        The width, so that nothing is clipped at the dock's default width. The height,
        because napari 0.9.0 gives a plugin panel a Maximum vertical size policy, under
        which a dock can never be taller than its widget's hint, and a scroll area's
        hint is capped by Qt at 24 lines of text, leaving empty space beneath the
        panel. Asking for the content's full height lets the dock take whatever the
        window has, and the scroll area still takes over when that is less. The height
        is taken at the width the panel will actually have, because the wrapped lines
        are taller at a narrow width and the inner widget has not been laid out at all
        when the hint is first read.
        """
        if getattr(self, "_scroll_area", None) is None or getattr(self, "_inner", None) is None:
            return super().sizeHint()
        width = self._panel_width()
        content_width = max(1, width - self._chrome_width())
        height = self._inner.sizeHint().height()
        layout = self._inner.layout()
        if layout is not None and layout.hasHeightForWidth():
            height = max(height, layout.heightForWidth(content_width))
        margins = self.layout().contentsMargins()
        return QSize(width, height + 2 * self._scroll_area.frameWidth() + margins.top() + margins.bottom())

    def _elide_middle(self, text: str, budget: int) -> str:
        """Shorten a name from the middle, in this panel's font."""
        return _elide_middle(QFontMetrics(self.font()), text, budget)

    def _rows_height(self, count: int) -> int:
        """A floor for the grid's height, derived from the rows it has.

        The layout's own hint is used when it is available. This is the backstop for
        when it is not, so a list can never be given a height that hides it.
        """
        rows = (count + self.LIST_COLUMNS - 1) // self.LIST_COLUMNS
        return max(1, rows) * self.ROW_HEIGHT

    def _fit_list_area(self, area: QScrollArea | None, count: int) -> None:
        """Show a short list whole. Give a long one a scroll bar and a cap.

        A scroll area inside the widget's own scroll area is worth avoiding, so it only
        appears when the list genuinely cannot be shown at once.
        """
        if area is None:
            return
        inner = area.widget()
        layout = inner.layout() if inner is not None else None
        # What the rows say they need, against the arithmetic beside it; the larger
        # wins. At the default font that is always the arithmetic, and `wanted` takes
        # over when a row really is taller, as it is under a large accessibility font.
        wanted = layout.sizeHint().height() if layout is not None else 0
        if count <= self.SHORT_LIST_LIMIT:
            area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setFixedHeight(max(wanted, self._rows_height(count)))
        else:
            area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            area.setMinimumHeight(0)
            area.setMaximumHeight(16_777_215)
            area.setFixedHeight(220)
        # The lists are part of the content height the panel asks for, and a dock under
        # a Maximum policy re-reads the hint only when told to.
        if self._update_button is not None:
            self._refresh_panel_size()

    def showEvent(self, event) -> None:
        """Start watching free memory once the widget is actually on screen."""
        super().showEvent(event)
        self._memory_timer.start()

    def hideEvent(self, event) -> None:
        """Stop watching when hidden. A hidden widget shows nobody anything."""
        self._memory_timer.stop()
        super().hideEvent(event)

    def _on_memory_tick(self) -> None:
        """Refresh the free-memory figure, and the Auto verdict if it has settled.

        The decision that matters is made at Load, by the same function. This
        only keeps what is on screen honest between now and then.
        """
        if not self._sizes:
            return
        strategy = self.resolve_strategy()
        if not self._memory_auto_radio.isChecked():
            self._strategy_label.setText(strategy.reason)
            self._summary_label.setText(self._summary_text(strategy))
            return
        if strategy.mode == self._pending_auto_mode:
            self._strategy_label.setText(strategy.reason)
            self._summary_label.setText(self._summary_text(strategy))
            self._sync_resampling_enabled(strategy.mode)
        self._pending_auto_mode = strategy.mode

    def closeEvent(self, event) -> None:
        """Release the viewer listener before the widget goes away.

        napari keeps the viewer alive across dock-widget open and close cycles, so
        without this each cycle leaves another live callback on it.
        """
        self._memory_timer.stop()
        self._release_viewer_listeners()
        super().closeEvent(event)

    def _release_viewer_listeners(self) -> None:
        """Let go of the viewer's signals, whether or not we ever reached them.

        Idempotent, and callable twice, because it has callers that do not know about
        each other: closeEvent, a build that is unwinding, and the build's own handler
        for a layer list that would not be followed.
        """
        if self._selection_events is not None:
            with contextlib.suppress(Exception):
                self._selection_events.disconnect(self._update_layer_state_label)
            self._selection_events = None
        if self._layer_list_events is not None:
            for signal in ("inserted", "removed"):
                for callback in (self._refresh_annotation_warning, self._refresh_update_button):
                    with contextlib.suppress(Exception):
                        getattr(self._layer_list_events, signal).disconnect(callback)
            self._layer_list_events = None

    #: How wide a row's name may be, in PIXELS, before it is elided in the middle,
    #: until the row is laid out and the button knows its real width. Pixels, because a
    #: budget in characters would be wrong on any font but the one it was measured
    #: with; explicit, because a budget derived from the panel width chases a width the
    #: row itself sets.
    ROW_NAME_BUDGET = 160

    def _file_list(self) -> FileList:
        """The open ND2s of this widget's viewer."""
        return for_viewer(self.viewer)

    def _rebuild_file_rows(self) -> None:
        """One row per open file: its name, whether it is loaded, and an x.

        Rebuilt rather than patched. The rows are cheap, the states they show change
        for reasons outside this widget (a user deleting layers), and a list that is
        rebuilt cannot drift from the model it describes.
        """
        while self._file_rows_layout.count():
            item = self._file_rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        listing = self._file_list()
        current = listing.current
        for entry in listing.entries():
            loaded = entry.is_loaded(self.viewer)
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)

            label = listing.label(entry)
            choose = _ElidingButton(label)
            choose.setCheckable(True)
            choose.setChecked(entry is current)
            choose.setToolTip(
                f"{entry.path}\n\n"
                + (
                    "Its layers are in the viewer."
                    if loaded
                    else "Its layers are not in the viewer. Press Update to load them again."
                )
                + (
                    f"\n\nOpen number {entry.occurrence} of this file. Each open has its own layers "
                    "and its own selection."
                    if label != entry.name
                    else ""
                )
            )
            choose.clicked.connect(partial(self._show_entry, entry))
            layout.addWidget(choose, 1)

            state = QLabel("loaded" if loaded else "not loaded")
            state.setEnabled(loaded)
            layout.addWidget(state)

            drop = QPushButton("x")
            drop.setFixedWidth(24)
            drop.setToolTip(f"Remove '{label}' from this list.")
            drop.clicked.connect(partial(self._forget_entry, entry))
            layout.addWidget(drop)

            self._file_rows_layout.addWidget(row)
        # The rows are part of what decides the panel's width and height.
        self._refresh_panel_size()

    def _state_from_snapshot(self, snapshot: dict) -> dict:
        """What ``_adopt_file`` needs, taken from a snapshot rather than a file.

        No open, no read, no stat. Switching between two open files is a change of what
        the panel is describing and must not touch the disk, which is also what makes
        it safe on a file that has since been unplugged.
        """
        return {
            "path": str(snapshot["path"]),
            "sizes": {str(k): int(v) for k, v in dict(snapshot.get("sizes") or {}).items()},
            "dtype": np.dtype(snapshot.get("dtype", "uint16")),
            "axes": [str(ax) for ax in snapshot.get("axes") or []],
            "voxel_um": dict(snapshot.get("voxel_um") or {}),
            "dask_chunk": snapshot.get("dask_chunk"),
            "stamp": snapshot.get("stamp"),
            "is_rgb": bool(snapshot.get("is_rgb", False)),
            "channel_names": list(snapshot.get("channel_names") or []),
            "position_names": list(snapshot.get("position_names") or []),
        }

    def _every_control(self) -> list:
        """Everything on the panel that emits when it is set."""
        return [
            self._file_edit,
            self._memory_auto_radio,
            self._memory_lazy_radio,
            self._memory_eager_radio,
            self._units_pixels_radio,
            self._units_physical_radio,
            self._resample_off_radio,
            self._resample_iso_radio,
            self._resample_custom_radio,
            self._interp_combo,
            self._target_z_spin,
            self._target_y_spin,
            self._target_x_spin,
            self._keep_ratio_checkbox,
            self._unit_px_button,
            self._unit_um_button,
            *self._channel_checkboxes,
            *self._position_checkboxes,
        ]

    def _show_entry(self, entry: FileEntry) -> None:
        """Show this file. Loads nothing, reads nothing, changes no layer.

        Two guards, and both are needed. The flag stops a handler acting when a signal
        does get through, and it is the only thing that can cover the tick lists,
        because they are rebuilt here and a checkbox that did not exist a moment ago
        cannot have been blocked in advance. The blockers stop the handlers that do not
        consult the flag: putting a remembered selection back sets the units radio,
        whose handler writes the viewer's settings, so without them showing a file
        quietly rewrites a setting for it.
        """
        listing = self._file_list()
        # What is ticked right now belongs to the row being left, so that switching
        # away and back shows the same panel. Written here rather than by whatever last
        # drew a label, because a label that writes puts the panel's transient state
        # into whichever row it happens to find.
        leaving = listing.current
        if leaving is not None and leaving is not entry and leaving.path == self._path:
            leaving.selection = self._selection_now()
        if not listing.select(entry):
            return
        self._hydrating = True
        blockers = [QSignalBlocker(control) for control in self._every_control()]
        try:
            self._adopt_file(
                **self._state_from_snapshot(entry.snapshot),
                ticked=tuple(entry.selection.channels),
            )
            self._file_edit.setText(entry.path)
            self._apply_selection(entry.selection)
        except Exception as exc:
            _suppressed(f"show '{entry.name}'", exc)
        finally:
            del blockers
            self._hydrating = False
        self._update_result_shape_labels()
        self._rebuild_file_rows()

    def _apply_selection(self, selection: Selection) -> None:
        """Put an entry's remembered selection back on the controls."""
        for index, box in enumerate(self._channel_checkboxes):
            box.setChecked(index in selection.channels)
        for index, box in enumerate(self._position_checkboxes):
            box.setChecked(index in selection.positions)
        {"lazy": self._memory_lazy_radio, "eager": self._memory_eager_radio}.get(
            selection.memory, self._memory_auto_radio
        ).setChecked(True)
        (self._units_physical_radio if selection.units == "physical" else self._units_pixels_radio).setChecked(True)
        {"isotropic": self._resample_iso_radio, "custom": self._resample_custom_radio}.get(
            selection.resample, self._resample_off_radio
        ).setChecked(True)
        for spin, value in zip(
            (self._target_z_spin, self._target_y_spin, self._target_x_spin), selection.targets, strict=False
        ):
            spin.setValue(max(spin.minimum(), int(value)))
        self._interp_combo.setCurrentText(selection.interpolation)
        self._keep_ratio_checkbox.setChecked(bool(selection.keep_ratio))

    def _forget_entry(self, entry: FileEntry) -> None:
        """Take a file out of the list, and ask what to do with its layers.

        Asked rather than assumed, in both directions. Removing the row and leaving the
        layers is a reasonable thing to want, and so is clearing both. Layers this
        plugin did not load are never in the answer, because the group is resolved by
        identity.
        """
        listing = self._file_list()
        label = listing.label(entry)
        # Which row, by identity. One path can have several rows, so comparing the path
        # would call every one of them the one being shown.
        showing = entry is listing.current
        layers = entry.layers(self.viewer)
        if layers:
            if self._no_one_to_ask():
                # Refused rather than answered, because the two answers do opposite
                # things to the layers and neither is safe to pick for somebody.
                self._notify(
                    f"'{label}' was not removed, because it has {len(layers)} layer(s) in the viewer and "
                    "there is no way to ask whether those should go too. Delete them from the layer list "
                    "first, or remove the row with the panel open."
                )
                return
            answer = QMessageBox.question(
                self,
                "Remove its layers too?",
                f"'{label}' has {len(layers)} layer(s) in the viewer.\n\nRemove them as well?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return
            if answer == QMessageBox.StandardButton.Yes:
                self._roll_back(layers)
        listing.remove(entry)
        if showing:
            remaining = listing.current
            if remaining is None:
                self._forget_file()
            else:
                self._show_entry(remaining)
        self._rebuild_file_rows()
        self._update_layer_state_label()

    def _path_problem(self, target: str) -> str:
        """Why this path cannot be an ND2 to open, or ``""`` when it can be.

        Checked before the file is opened so the message names the actual problem.
        "could not be read as an ND2 file" for a directory, or for a path with a typo
        in it, sends someone to look at the wrong thing.
        """
        candidate = Path(target)
        if candidate.is_dir():
            return f"'{candidate.name}' is a folder. Type the path to an .nd2 file inside it."
        if not candidate.exists():
            return f"'{candidate.name}' does not exist at that path. Check the spelling, or press Browse."
        if not candidate.is_file():
            return f"'{candidate.name}' is not a file."
        if candidate.suffix.lower() != ".nd2":
            return f"'{candidate.name}' is not an .nd2 file. This plugin reads ND2 only."
        return ""

    def _open_typed_path(self) -> None:
        """Read the typed path and load it, or change nothing and say why.

        The field is editable, so "nothing changes on failure" cannot mean the panel
        looks untouched: the invalid text the user typed is theirs and stays visible.
        What it does mean is that the draft and the accepted path are different things.
        ``self._path`` is only ever written once a file has been read successfully, so
        on failure the preview, the tick lists, the registry, the layers already in the
        viewer and the path a later Load will use are all exactly what they were.

        On success this produces a NEW load group with the default selection. Nothing
        already in the viewer is removed and nothing is reloaded: opening another file
        is an addition.
        """
        draft = self._file_edit.text().strip()
        if not draft:
            self._notify("Type the path to an ND2 file, or press Browse.")
            return

        try:
            target = absolute_path(draft)
        except (OSError, RuntimeError, ValueError) as exc:
            # expanduser raises RuntimeError for a "~user" with no home, and
            # resolve raises ValueError for an embedded null byte.
            self._notify(f"'{draft}' is not a usable path: {type(exc).__name__}: {exc}")
            return

        problem = self._path_problem(target)
        if problem:
            self._notify(problem)
            return

        try:
            state = self._read_file_state(target)
        except SourceChangedError as exc:
            self._notify(str(exc))
            return
        except Exception as exc:
            self._notify(_describe_file_error(target, exc))
            return

        # Nothing above this line has changed anything. Everything below it has.
        self._forget_file()
        self._adopt_file(**state)
        self._file_edit.setText(self._path)
        self._load_into_napari()

    def _browse_file(self) -> None:
        """Choose a file with the system dialog, where there is somebody to choose.

        Unguarded, a script calling this blocks for ever while ``_no_one_to_ask()``
        reports True. A file chooser has no safe default answer, so it is refused
        rather than answered; ``set_path`` is the same act without a dialog and is what
        a script has instead.
        """
        if self._no_one_to_ask():
            self._notify(
                "No file was chosen, because there is no window to put a file chooser on. Call "
                "set_path('/path/to/file.nd2') instead, or open the panel and press Browse."
            )
            return
        path, _ = QFileDialog.getOpenFileName(self, "Select ND2", "", "ND2 files (*.nd2)")
        if not path:
            return
        self.set_path(path)

    def set_path(self, path: str) -> None:
        """Populate the file field with ``path`` and read its metadata.

        No-op if ``path`` is empty. An unreadable file is reported and otherwise
        ignored: this runs inside a Qt slot, both from Browse and from a drag and drop,
        and an exception escaping here would surface as a traceback with no indication
        of which file caused it.
        """
        if not path:
            return
        # Anchored absolute at the point it is accepted, before anything reads it: a
        # relative path stops resolving the moment something changes the working
        # directory.
        #
        # Absolute, and deliberately NOT resolved. resolve() follows symlinks, so
        # opening a link would store the target and name every layer after a file the
        # user never typed. abspath normalises ".." without asking the filesystem what
        # anything points at. It can still fail on a path with an embedded null byte,
        # which is not this method's business to decide, so a failure here keeps the
        # text the user gave.
        try:
            path = absolute_path(path)
        except (OSError, RuntimeError, ValueError) as exc:
            # Not OSError alone. expanduser raises RuntimeError for a "~user" whose
            # home cannot be determined, and resolve raises ValueError for an embedded
            # null byte. Both would otherwise leave this method as a traceback naming
            # no file, which is what it exists to prevent.
            _suppressed(f"resolve '{path}' to an absolute path", exc, expected=True)
        self._file_edit.setText(path)
        # Cleared before the read, not after it. _read_metadata assigns its state only
        # once every read has succeeded, so without this a file that fails partway
        # leaves the previous file's path, sizes, axes, voxel size, names and ticked
        # boxes in place and Load loads the previous file under its own name.
        # Cancelling the dialog never reaches here, so cancelling still keeps what was
        # already loaded.
        self._forget_file()
        try:
            self._read_metadata(path)
        except SourceChangedError as exc:
            # Already phrased in terms of the file. Passing it through
            # _describe_file_error would bury it under "could not be read as an ND2
            # file", which is not what went wrong.
            self._notify(str(exc))
        except Exception as exc:
            self._notify(_describe_file_error(path, exc))

    def _forget_file(self) -> None:
        """Drop everything that describes one file, back to the no-file state.

        Every field ``_read_metadata`` writes on success is reset here, so the two
        cannot drift apart. The widget is left in the state it had before any file was
        chosen rather than in a half-described one.
        """
        self._sizes = {}
        self._dtype = np.dtype(np.uint16)
        self._axes = []
        self._path = ""
        self._voxel_um = {"Z": None, "Y": None, "X": None}
        self._dask_chunk = None
        self._stamp = None
        self._lazy_failure = ""
        self._file_is_rgb = False
        self._channel_names = []
        self._position_names = []
        # Said once for this file, so it belongs to the file too.
        self._volume_note_shown = False

        self._axes_label.setText("-")
        self._voxel_label.setText("-")
        self._resample_warning_label.setText("")
        # The custom-shape targets are written by a helper _read_metadata calls, not by
        # _read_metadata itself, so they have to be reset by name here or they keep the
        # forgotten file's Z, Y and X.
        for spin in (self._target_z_spin, self._target_y_spin, self._target_x_spin):
            spin.blockSignals(True)
            spin.setValue(1)
            spin.setEnabled(False)
            spin.blockSignals(False)
        self._rebuild_position_checkboxes()
        self._rebuild_channel_checkboxes()
        self._update_result_shape_labels()

    def _read_metadata(self, path: str) -> None:
        """Read one file and describe it in the panel."""
        self._adopt_file(**self._read_file_state(path))

    def _read_file_state(self, path: str) -> dict:
        """Everything the panel needs about one file, without changing the panel.

        Reading and adopting are separate so that a read can fail without having
        already thrown away the file the panel was describing. Browse deliberately
        forgets first, because it is answering "show me this other file". Typing a path
        and pressing Open is not that: a path that turns out to be unreadable must
        leave what is loaded exactly as it was.

        Raises:
            SourceChangedError: the file was replaced while it was being read.
            OSError: the file cannot be read.
        """
        # Stamped before the open and checked again after the close, because the file
        # can be replaced during the read itself and a single stamp would then describe
        # a file that was already gone.
        baseline = stamp_file(path)
        with nd2.ND2File(path) as nd2_file:
            sizes = dict(nd2_file.sizes)
            axes = list(sizes.keys())
            metadata = nd2_file.metadata
            voxel_um = _safe_voxel_sizes_um(nd2_file)
            attributes = nd2_file.attributes
            is_legacy = bool(getattr(nd2_file, "is_legacy", False))
            file_is_rgb = bool(getattr(nd2_file, "is_rgb", False))
            # What a lazy layer costs per displayed plane comes from the file's real
            # chunking, not from an assumption: nd2 chunks a whole frame, which for a
            # multi-channel file is every channel at once. Building the graph decodes
            # nothing, so this is safe even for a legacy file with no decoder installed
            # -- guarded anyway, because a missing figure only costs a fallback.
            dask_chunk = None
            try:
                dask_chunk = tuple(int(c) for c in nd2_file.to_dask(**LAZY_KWARGS).chunksize)
            except Exception as exc:
                dask_chunk = None
                _suppressed("read the file's dask chunking, so the per-plane figure falls back", exc, expected=True)

        check_unchanged(path, baseline, when="the file could be described")

        # Say this now rather than on Load. nd2 only misses imagecodecs when it decodes
        # a frame, and in lazy mode that is inside napari's renderer, where it surfaces
        # as a traceback with no mention of the file. Metadata reads fine either way,
        # so browsing a legacy file looks healthy right up to the point where it is not.
        if is_legacy and not imagecodecs_available():
            self._notify(f"'{Path(path).name}': {_LEGACY_HINT}")

        c_count = int(sizes.get("C", 1))
        p_count = int(sizes.get("P", 1))
        channel_names = _safe_channel_names(metadata, c_count)
        position_names = _safe_position_names(metadata, p_count)

        return {
            "path": path,
            "sizes": {k: int(v) for k, v in sizes.items()},
            "dtype": _dtype_from_attributes(attributes),
            "axes": axes,
            "voxel_um": voxel_um,
            "dask_chunk": dask_chunk,
            "stamp": baseline,
            "is_rgb": file_is_rgb,
            "channel_names": channel_names,
            "position_names": position_names,
        }

    def _adopt_file(
        self,
        *,
        path: str,
        sizes: dict[str, int],
        dtype,
        axes: list[str],
        voxel_um: dict[str, float | None],
        dask_chunk,
        stamp,
        is_rgb: bool,
        channel_names: list[str],
        position_names: list[str],
        ticked: tuple[int, ...] | None = None,
    ) -> None:
        """Describe one file in the panel, from facts somebody else has read.

        Shared by a read of the file and by a prefill after a drag and drop, so the two
        cannot describe the same file differently. Everything here is assignment and
        layout: nothing opens a file, which is what lets a drop read the file once
        rather than twice.
        """
        self._sizes = dict(sizes)
        self._dtype = np.dtype(dtype)
        self._axes = list(axes)
        self._path = path
        self._voxel_um = dict(voxel_um)
        self._dask_chunk = dask_chunk
        self._stamp = stamp
        self._lazy_failure = ""
        self._file_is_rgb = bool(is_rgb)
        self._channel_names = list(channel_names)
        self._position_names = list(position_names)

        # One line, the file's own axis order, nothing padded in: a 512x512 image is not
        # (512, 512, 1, 1, 1). The channel and position names are not repeated here --
        # the tick lists below carry them.
        self._axes_label.setText(
            " · ".join(f"{ax} {self._sizes[ax]}" for ax in self._axes) + f"    {np.dtype(self._dtype).name}"
        )
        self._voxel_label.setText(
            f"{_format_voxel(self._voxel_um.get('X'))} × {_format_voxel(self._voxel_um.get('Y'))} × "
            f"{_format_voxel(self._voxel_um.get('Z'))} µm  (X × Y × Z)"
        )

        self._rebuild_position_checkboxes()
        self._rebuild_channel_checkboxes(ticked=ticked)
        self._set_manual_targets_from_iso_shape()
        # Last, and only here: every label that depends on the selection is written
        # after the tick lists exist, or the strategy line describes a one-channel,
        # one-position load.
        self._update_result_shape_labels()

    def prefill(self, snapshot: dict) -> None:
        """Describe a load that has already happened, without reopening the file.

        The bridge calls this after a drag and drop, with what the reader learned while
        it was reading, so the choice the panel offers -- other positions, resampling,
        microns -- is one click away and costs no second read.

        Named, and called on exactly what ``add_plugin_dock_widget`` handed back.
        Nothing looks a widget up by title and nothing tests for a method to see
        whether an object will do.

        Never raises. It runs from a Qt timer, where an exception is an
        unhandled-error dialog about a panel that was only being filled in.
        """
        try:
            self._forget_file()
            # Ticked to match what was actually loaded, whatever that was. Prefill
            # describes a load that has already happened and does not propose a
            # different one, so the first Update after a drop finds no difference.
            # Anything else would delete layers for a user who had changed nothing.
            loaded = snapshot.get("loaded_channels")
            self._adopt_file(
                **self._state_from_snapshot(snapshot),
                ticked=None if loaded is None else tuple(int(index) for index in loaded),
            )
            self._file_edit.setText(self._path)
            # PIXELS, because that is what the drop built: `_reader.py` writes
            # `coordinate_mode="pixel"` and a scale of all ones for every layer it
            # returns, and it is the only thing that reads a dropped file. The units
            # control is per VIEWER, so without this it keeps whatever an earlier file
            # left it at and the panel offers to rescale a drop that needs nothing. The
            # row keeps its own units, so switching back to an earlier file's row still
            # shows it in microns.
            self._put_units_control(False)
            self._rebuild_file_rows()
            self._say_which_channels_were_skipped(snapshot)
            # LAST. Everything above -- the ticks, the file, the units control --
            # changes what the difference would say, and nothing above recomputes the
            # line under the button, so without this the panel shows a stale offer
            # until some later Qt event happens to refresh it.
            self._refresh_update_button()
        except Exception as exc:
            _suppressed("prefill the panel from a completed load", exc)
            self._forget_file()

    def _say_which_channels_were_skipped(self, snapshot: dict) -> None:
        """One line, after a drop, naming what was left out, why, and how to get it.

        Said once and only when something was skipped. A default that acts without
        being asked has to say so, which is the difference between a default and a
        silent loss.

        What it must not say is anything about the pixels. The rule reads names and
        never opens a plane, so it cannot know whether a channel called Blank holds an
        image -- and plenty do.
        """
        skipped = [int(index) for index in (snapshot.get("skipped_channels") or [])]
        if not skipped:
            return
        # Grouped by name, because a file with four channels called Blank should not
        # produce a sentence that says Blank four times. Each group carries its OWN
        # indices: listing every index at the end of the sentence would assert a
        # name-to-index mapping that is false whenever two groups differ in size.
        grouped: dict[str, list[int]] = {}
        for index in skipped:
            given = str(self._channel_names[index]).strip() if index < len(self._channel_names) else ""
            grouped.setdefault(f"'{given}'" if given else "unnamed", []).append(index)
        named = ", ".join(f"{label} at {_joined(f'C{index}' for index in places)}" for label, places in grouped.items())
        one = len(skipped) == 1
        self._notify(
            f"{len(skipped)} of {len(self._channel_names)} channels {'was' if one else 'were'} not loaded by "
            f"the drop default: {named}. The default leaves out a channel whose whole name is blank "
            f"or black, compared without case, and a channel the file did not name. It reads names "
            f"and never pixels, so Background, Empty, None and Blackout are ordinary names and are "
            f"loaded. "
            f"{'It is' if one else 'They are'} still in the channel list below, unticked. Tick and "
            f"press Update to load {'it' if one else 'them'}."
        )

    def _rgb_ready(self) -> bool:
        """Whether this file's sample axis can be handed to napari as colour.

        Three conditions, and all three are needed. nd2's own ``is_rgb`` is true for 3
        or 4 components per channel, but it only puts an ``S`` axis in ``sizes`` at 3:
        at 4 it folds the components into ``C`` instead, so ``is_rgb`` alone would
        claim a colour axis that is not there. ``S`` last is what ``rgb=True`` means to
        napari, which reads the trailing axis. And napari raises ValueError unless that
        axis is 3 or 4 long, so the length is checked rather than assumed.

        A file that fails any of these still loads. Its sample axis becomes an ordinary
        dimension instead, which is a slider rather than a crash.
        """
        return (
            bool(self._file_is_rgb)
            and bool(self._axes)
            and self._axes[-1] == "S"
            and int(self._sizes.get("S", 0)) in (3, 4)
        )

    def _layer_axes(self) -> list[str]:
        """Axes that become layer dimensions carrying a scale and an axis label.

        P and C are split into separate layers. S is nd2's RGB sample axis: when it can
        be handed over as colour it is a component rather than a coordinate, so napari
        takes it via ``rgb=True`` and it gets no scale entry and no slider. When it
        cannot, it stays an ordinary axis.
        """
        dropped = {"P", "C", "S"} if self._rgb_ready() else {"P", "C"}
        return [ax for ax in self._axes if ax not in dropped]

    def _array_axes(self) -> list[str]:
        """Axes of the per-layer array. The file's own order, minus P and C."""
        return [ax for ax in self._axes if ax not in {"P", "C"}]

    def _has_samples(self) -> bool:
        """Whether the file carries RGB samples on nd2's ``S`` axis."""
        return "S" in self._axes

    def _estimate_data_bytes(self) -> int:
        if self._sizes and self._dtype is not None and self._axes:
            axes_wo_pc = self._array_axes()
            if not axes_wo_pc:
                return 0

            base_shape = tuple(int(self._sizes[ax]) for ax in axes_wo_pc)
            # Zero ticked is zero bytes, not one layer's worth: the summary and the
            # strategy line both read this, and "1" there would describe a selection
            # that loads nothing.
            selected_channels = len(self._selected_channels()) if self._channel_checkboxes else 1
            selected_positions = len(self._selected_positions()) if self._position_checkboxes else 1
            if selected_channels == 0 or selected_positions == 0:
                return 0

            # Always the eager cost, including any resampling asked for. See
            # resolve_strategy: defining it any other way makes the estimate depend on
            # the decision it feeds.
            iso_shape = shape_after_zoom(base_shape, self._isotropic_zoom(axes_wo_pc, base_shape))
            manual_shape = shape_after_zoom(iso_shape, self._manual_zoom(iso_shape, axes_wo_pc))

            pixels_per_layer = 1
            for dim in manual_shape:
                pixels_per_layer *= int(dim)

            return pixels_per_layer * selected_channels * selected_positions * int(np.dtype(self._dtype).itemsize)
        return 0

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        """The shared formatter. Kept as a method because the whole widget calls it."""
        return format_bytes(num_bytes)

    def resolve_strategy(self) -> Strategy:
        """Work out how the next Load behaves, and what to say about it.

        The single source of truth. Whether the resampling group is enabled, the result
        shape, the memory line and the summary line all read this one value, because
        deriving them separately lets them disagree.

        ``eager_bytes`` is always the cost of an *eager* load of the current selection,
        including any resampling asked for. That is deliberate: "would an eager load
        fit?" is the question Auto exists to answer, and defining it any other way
        makes it depend on the answer. The lazy figures are separate precisely so a
        lazy load can be described by what it actually costs.
        """
        eager = self._estimate_data_bytes()
        free = available_ram_bytes()
        plane, stack, insert = self._lazy_costs()
        layers = self._layer_count()
        failure = self._lazy_failure

        def made(mode: str, reason: str) -> Strategy:
            return Strategy(mode, reason, eager, free, plane, stack, layers, failure, insert)

        if failure:
            # to_dask() has already been tried on this file and raised, so there is no
            # lazy mode left to resolve to whatever the radios say. Eager is the only
            # remaining way to read it, and the load asks before spending the memory
            # rather than reporting it afterwards.
            free_text = "free memory unknown" if free is None else f"{self._format_bytes(free)} free"
            return made(
                "eager",
                f"Eager: {self._format_bytes(eager)} into RAM ({free_text}). "
                f"This file cannot be read lazily: {failure}",
            )

        if self._memory_lazy_radio.isChecked():
            # Scaled by the POSITION count and not by the layer count, which are
            # different numbers whenever more than one channel is ticked. nd2 chunks a
            # whole frame across every channel, so the per-channel layers of one
            # position share the read, while a second position is a different index
            # into the chunk grid and reads its own.
            opening = (
                f"Lazy (Dask): {self._format_bytes(insert)} read to load "
                f"{layers} layer{'s' if layers != 1 else ''}, then "
                f"{self._format_bytes(plane)} each time the displayed plane changes."
            )
            in_3d, said_eager = self._in_3d_sentence(stack, layers, eager)
            tail = "" if said_eager else f" Eager would need {self._format_bytes(eager)}."
            return made("lazy", f"{opening}{in_3d}{tail}")
        if self._memory_eager_radio.isChecked():
            if free is None:
                # No claim about fitting, because nothing here knows whether it does.
                # Eager was asked for explicitly and still happens.
                return made("eager", f"Eager: {self._format_bytes(eager)} into RAM (free memory unknown).")
            over = " -- more than is free" if eager > free else ""
            return made(
                "eager",
                f"Eager: {self._format_bytes(eager)} into RAM ({self._format_bytes(free)} free){over}.",
            )

        # Auto. A resample first, because it is the one thing lazy cannot do at all:
        # asking for one is how a user tells Auto that this load has to be eager.
        # Resolving lazy here would drop the resample and record it in the recipe
        # anyway, leaving a difference that never closes.
        if self._resample_asked():
            free_text = "free memory unknown" if free is None else f"{self._format_bytes(free)} free"
            return made(
                "eager",
                f"Auto: eager, because a resample is only applied to an eager read. "
                f"{self._format_bytes(eager)} into RAM ({free_text}).",
            )
        settled = self._auto_already_answered(eager, free)
        if settled:
            # Auto is one decision per load, not one per press. Its rule compares the
            # size of the SELECTION against free memory, so unticking a position moves
            # the answer and would rebuild every layer that survived the untick.
            return made(
                settled,
                f"Auto: {settled}, the answer it gave when these layers were loaded. "
                f"{self._format_bytes(eager)} eager, choose Lazy or Eager to change it.",
            )
        # Size next, because running out of memory is the failure that cannot be
        # undone. A time axis is an additional reason, not the rule.
        if free is None:
            # Auto exists to answer "does an eager load fit?". With no reading of free
            # memory that question has no answer, and lazy is the choice that cannot
            # exhaust a machine whose limits are unknown.
            return made(
                "lazy",
                f"Auto: lazy (Dask), because free memory unknown. Eager would need {self._format_bytes(eager)}.",
            )
        if eager > 0.5 * free:
            return made(
                "lazy",
                f"Auto: lazy (Dask). Eager would need {self._format_bytes(eager)} of {self._format_bytes(free)} free.",
            )
        t_count = int(self._sizes.get("T", 1))
        if "T" in self._axes and t_count > 1:
            return made(
                "lazy",
                f"Auto: lazy (Dask) because of the T axis. Eager would need {self._format_bytes(eager)}.",
            )
        return made("eager", f"Eager: {self._format_bytes(eager)} into RAM ({self._format_bytes(free)} free).")

    def _stacks_are_one_volume(self) -> bool:
        """Whether every stack the selection produces is a channel of one volume.

        True for a single position with no time axis. Then the stacks are the channels
        of the same acquisition, they are all pulled to show it in 3D, and their total
        is the number worth quoting. With several positions or several timepoints the
        total is not what 3D costs: the hook computes the active layer's volume and the
        sliders decide which, so a per-stack figure is the honest one.
        """
        positions = len(self._selected_positions()) if self._position_checkboxes else 1
        has_time = "T" in self._axes and int(self._sizes.get("T", 1)) > 1
        return positions <= 1 and not has_time

    def _in_3d_sentence(self, stack: int, layers: int, eager: int) -> tuple[str, bool]:
        """What switching to 3D costs, and whether that sentence named the eager figure.

        HOLDS, not reads, and the verb is load-bearing. The figure is Z by Y by X for
        one layer, which is the memory the volume occupies and the thing that can
        exhaust a machine. The DISK READ to get there is larger by the channel count,
        because every block nd2 hands back spans all channels.

        The two coincide in the one-volume case, where every channel of a single
        position is pulled and each block is read once and shared, so the total held
        over all the layers equals the total read. They diverge per stack, which is why
        this says holds and not pulls.

        When the stacks are one volume their total is usually exactly what an eager
        load would have cost -- same voxels, same dtype -- and printing the two as
        unrelated numbers invites the reader to add them. Saying so is only safe when
        they really are equal, which resampling can break: an eager estimate includes
        the resample an eager load would perform, and a lazy load performs none. So the
        claim is made on the computed equality, not on the shape of the selection
        alone.
        """
        if not stack:
            return "", False
        if not self._stacks_are_one_volume():
            return f" 3D holds {self._format_bytes(stack)} per stack.", False
        total = stack * layers
        pulls = "the whole stack" if layers == 1 else f"all {layers} stacks"
        if total == eager:
            return f" 3D holds {pulls}: {self._format_bytes(total)}, the same as eager.", True
        return f" 3D holds {pulls}: {self._format_bytes(total)}.", False

    def _layer_count(self) -> int:
        """How many layers the current selection produces."""
        channels = len(self._selected_channels()) if self._channel_checkboxes else 1
        positions = len(self._selected_positions()) if self._position_checkboxes else 1
        return max(0, channels * positions)

    def _lazy_costs(self) -> tuple[int, int, int]:
        """Bytes per displayed plane, per 3D stack, and to insert this selection.

        Delegated to ``_core``, so the widget and the reader cannot drift into quoting
        different numbers for the same file.
        """
        if not self._sizes or not self._axes:
            return 0, 0, 0
        return lazy_costs(
            self._sizes,
            self._axes,
            self._dtype,
            self._dask_chunk,
            # Insertion scales with positions and not with channels, so the selection
            # has to reach the arithmetic rather than be applied to its result after.
            positions=len(self._selected_positions()) if self._position_checkboxes else 1,
            channels=len(self._selected_channels()) if self._channel_checkboxes else 1,
        )

    def _use_dask_for_load(self) -> bool:
        """Whether the next Load is lazy. Derived from ``resolve_strategy``."""
        return self.resolve_strategy().mode == "lazy"

    def _auto_already_answered(self, eager_bytes: int, free: int | None) -> str:
        """What Auto said when this file's layers were built, while they are there.

        ``""`` for a file nothing has loaded, and for a row whose layers have all been
        deleted, because then there is nothing for the answer to be consistent with and
        the question is open again. An explicit Lazy or Eager outranks it, and so does
        a resample, which only an eager read performs.

        A remembered EAGER answer stands only inside the band Auto would still say
        eager in. It is a tie-breaker for a selection that moved across the threshold
        and back, and never a way past it, because an answer given for two layers is
        not an answer about eighty and is no answer at all about a machine whose free
        memory has since become unreadable. A remembered LAZY answer stands whatever
        the reading, because lazy cannot exhaust anything.
        """
        entry = self._entry()
        if entry is None or not entry.resolved_memory or not entry.is_loaded(self.viewer):
            return ""
        settled = entry.resolved_memory
        if settled == "eager" and (free is None or eager_bytes > 0.5 * free):
            return ""
        return settled

    def _resample_asked(self) -> bool:
        """Whether the panel is asking for pixels to be INTERPOLATED.

        Asked of the SHAPE the settings would produce against the shape the file has,
        which is the only form of the question that is exact. The radio alone answers
        yes to a Custom target equal to the file's own shape, which is what the spin
        boxes are prefilled with; the three spin boxes alone are always Z, Y and X, so
        on a file whose per-layer axes are not three spatial ones they match nothing.
        Either would flip Auto to eager and offer to pull the whole group into memory
        for an interpolation with zoom factors of exactly 1.0 on every axis.

        Asked as if the load were eager, because that is what this is deciding.
        """
        if not (self._resample_iso_radio.isChecked() or self._resample_custom_radio.isChecked()):
            return False
        raw = tuple(int(self._sizes[ax]) for ax in self._array_axes() if ax in self._sizes)
        produced = self._resampled_shape()
        if not raw or not produced:
            # Nothing to compare, so the radio is the only answer there is.
            return True
        return tuple(produced) != raw

    def _forced_eager_over_budget(self) -> bool:
        """The load will be eager, and the estimate does not fit in free RAM.

        Read off the RESOLVED strategy rather than off the Memory radio, because Auto
        has a second way to reach eager: a resample, which only an eager read performs.
        Plain Auto can never reach this, since its own rule refuses eager above half of
        free memory.

        Not for the lazy-failure fallback, which has a confirmation of its own and
        would otherwise raise two dialogs about one press.

        A remembered Auto answer cannot reach this either: it is held inside Auto's own
        half-of-free band, and this fires above ALL of free memory. The band and this
        threshold each take their own live reading, so a machine whose free memory more
        than doubles between two reads can land between them, which costs a dialog
        nobody needed and is the safe direction.

        False when free memory is unknown: there is no threshold to be over, and a
        confirmation dialog quoting a number nobody measured would be worse than none.
        """
        free = available_ram_bytes()
        if free is None or self._lazy_failure:
            return False
        return self.resolve_strategy().mode == "eager" and self._estimate_data_bytes() > free

    def _on_strategy_inputs_changed(self, checked: bool = True) -> None:
        """Anything that can change the resolved strategy funnels through here.

        Once per change. A radio's ``toggled`` also fires for the button that was just
        unchecked, and at that moment no memory radio is checked at all, so acting on
        it computes every label against an answer nobody chose.
        """
        if not checked:
            return
        self._update_result_shape_labels()

    def _on_resample_mode_changed(self, checked: bool = True) -> None:
        """The resampling radios, once per change, for the same reason as above."""
        if not checked:
            return
        self._update_result_shape_labels()

    def _sync_resampling_enabled(self, mode: str) -> None:
        """Enable the resampling group unless Lazy was chosen outright.

        A lazy load hands the raw per-channel array to napari and performs no resample
        at all, so offering the controls under an explicit Lazy would promise a shape
        that is not going to be produced.

        Under Auto they stay live even while Auto is resolving lazy, because asking for
        a resample is how a user tells Auto that this load has to be eager, and a
        control that cannot be pressed cannot say that.

        Keyed on the RESOLVED mode and not on the radio alone, because the two can
        disagree: a file that cannot be read lazily resolves eager whatever the Lazy
        radio says, and that load can resample.
        """
        if self._resample_box is None:
            return
        refused = mode == "lazy" and not self._memory_auto_radio.isChecked()
        self._resample_box.setEnabled(not refused)
        self._resample_box.setToolTip("Resampling applies to eager loads only." if refused else "")

    def _put_units_control(self, physical: bool) -> None:
        """Move the radio and the per-viewer setting together, saying nothing.

        The visible control must never show a state that was not applied. A physical
        radio left lit after a load that went ahead in pixels is a panel describing
        layers that do not exist.

        Signals are blocked around the change: the handler this would otherwise fire
        re-reads the radios and rewrites the labels, in the middle of a load that is
        still deciding what those labels should say.

        BOTH RADIOS ARE BLOCKED BEFORE EITHER IS SET. They are one exclusive
        ``QButtonGroup``, so checking the first unchecks the second, and blocking them
        one at a time leaves the second live when it does -- which runs
        ``_update_result_shape_labels`` from inside a half-hydrated prefill.

        The setting moves with the radio because ``_selection_now`` reads the radio
        while ``_prepare_selection`` reads the setting, so one of them left behind is a
        panel and a press disagreeing about the same question.

        AND SO DOES THE ROW, the third place the answer is kept. ``_apply_update``
        writes ``entry.selection = self._selection_now()`` from the radio BEFORE the
        plan is computed, so a press that is then refused has already recorded the mode
        it asked for; ``_show_entry`` puts a row's units back on the radio, so a row
        left saying ``physical`` re-lights µm over pixel layers on the way back and
        offers the same refused transform again.
        """
        self._settings.use_physical_scale = physical
        entry = self._entry()
        if entry is not None:
            entry.selection = replace(entry.selection, units="physical" if physical else "pixel")
        wanted = self._units_physical_radio if physical else self._units_pixels_radio
        radios = (self._units_pixels_radio, self._units_physical_radio)
        blocked = [(radio, radio.blockSignals(True)) for radio in radios]
        try:
            for radio in radios:
                radio.setChecked(radio is wanted)
        finally:
            for radio, was in blocked:
                radio.blockSignals(was)
        self._update_units_label()

    def _snap_units_to(self, physical: bool, reason: str) -> None:
        """Put the units control back to what was really applied, and say why.

        Both directions, because both refusals exist. A group already in microns whose
        switch to pixels is refused must be left showing microns, or the panel is
        describing layers that do not exist in the other direction.
        """
        self._put_units_control(physical)
        self._notify(reason)

    def _snap_units_to_pixels(self, reason: str) -> None:
        """The pixel direction of :meth:`_snap_units_to`, which is the load path's."""
        self._snap_units_to(False, reason)

    def _on_physical_scale_changed(self) -> None:
        self._settings.use_physical_scale = self._units_physical_radio.isChecked()
        self._update_result_shape_labels()

    def _plugin_layers(self) -> list:
        """Layers still in the viewer that this plugin loaded, in viewer order.

        Membership is the load id, so a group the user deleted is absent. That is what
        makes "the most recent group" mean the most recent one that still exists rather
        than the highest id ever minted.
        """
        # Through _all_layers rather than registry.our_layers, so a viewer that refuses
        # its own layer list is still reported. The registry is a primitive and
        # deliberately says nothing.
        return [layer for layer in self._all_layers() if registry.owns(self.viewer, layer)]

    def _resolve_load_group(self) -> LoadGroup:
        """Which Load the units control is currently talking about.

        In order: the active layer's group, then any selected layer's group, then --
        only when nothing at all is selected -- the most recent group in the viewer.
        Active comes first because it is the layer napari's own controls are editing,
        so the two panels agree about the subject.

        A selection holding only foreign layers resolves to nothing rather than falling
        through to the most recent group, so clicking a labels layer cannot retag
        fifteen images.
        """
        ours = self._plugin_layers()
        if not ours:
            return LoadGroup("empty", [], "")

        try:
            selection = list(self.viewer.layers.selection)
            active = self.viewer.layers.selection.active
        except (AttributeError, TypeError) as exc:
            _suppressed("read the viewer's layer selection", exc)
            selection, active = [], None

        load_id = registry.load_id_of(self.viewer, active) if active is not None else None
        if load_id is None:
            load_id = next(
                (found for layer in selection if (found := registry.load_id_of(self.viewer, layer)) is not None),
                None,
            )
        if load_id is None and selection:
            return LoadGroup("foreign", [], "")
        if load_id is None:
            # Nothing selected, so the most recent group that still has layers, by
            # registration order: uuid4 does not order.
            load_id = registry.groups(self.viewer)[-1]

        group = registry.layers_of(self.viewer, load_id)
        return LoadGroup("ok", group, _group_source_name(group))

    def _apply_scale_to_group(self, physical: bool) -> None:
        """Slot boundary for the px and µm buttons. Nothing may escape from here.

        The same contract as Load and Update. An exception from a layer setter unwinding
        through Qt aborts the process, and inside napari the same press reaches the
        notification excepthook and becomes a traceback naming no file. The preflight
        below closes the routes that are foreseeable; this closes the class.

        Refuses to run while the panel is being hydrated. This one acts on layers the
        moment it is called, so of everything on the panel it is the one that would do
        real damage if a stray signal reached it while a different file was shown.
        """
        if self._hydrating:
            return
        try:
            self._apply_scale_to_group_now(physical)
        except Exception as exc:
            where = "µm" if physical else "pixel coordinates"
            self._notify(
                f"Switching to {where} failed: {type(exc).__name__}: {exc}. Some layers of the group "
                "may have moved and others not, so check the layer scales before measuring anything."
            )
            _suppressed(f"set the group to {where}", exc)
            self._update_layer_state_label()

    def _apply_scale_to_group_now(self, physical: bool) -> None:
        """Flip a whole load group between microns and pixels, without reloading.

        Sets each layer's scale to its stored physical voxel size (``physical=True``)
        or to ``(1, 1, 1)`` (``physical=False``), and keeps the 2D/3D hook's
        ``base_scale`` in sync so a later display-mode toggle does not revert it.

        The unit of action is the group, not the selection. One file loaded as fifteen
        layers is a single overlay, and flipping the four the user happened to have
        selected would pull them off the other eleven.

        A layer whose ``physical_scale`` contains None for some axis is skipped in the
        physical direction, because there is no complete scale to apply. The message
        names the missing axes: a button press with no visible effect and no
        explanation is its own defect.

        Args:
            physical: ``True`` to apply the physical micron scale, ``False`` to reset
                to pixel coordinates.
        """
        group = self._resolve_load_group()
        if group.status == "empty":
            self._notify("No layers loaded by this plugin are in the viewer.")
            return
        if group.status == "foreign":
            self._notify("The selected layers were not loaded by this plugin, so nothing was changed.")
            return

        # Annotations do not block this, in either direction. An annotation drawn while
        # the image was already in microns is stored in its own data space at scale 1,
        # which is a micron position, so returning the image to pixels moves it out
        # from under the annotation exactly as the other direction does. Neither
        # direction is the repair, so the panel warns about both and refuses neither.

        # BOTH DIRECTIONS, and before anything moves. A layer whose array no longer has
        # the layer's own number of dimensions raises out of napari's slicer on ANY
        # scale assignment, the pixel one included, and a layer whose stored scale is
        # not the layer's own length has nothing to apply in either direction. Asked
        # here rather than inside the loop, because a loop that finds out on its fourth
        # layer has already moved three, which is the mixed geometry this whole area
        # exists to prevent.
        blocked = self._untransformable_in_group(group.layers)
        if blocked:
            self._notify(f"{self._untransformable_refusal(group.name, physical, blocked)} Nothing was changed.")
            self._update_layer_state_label()
            return

        if physical:
            uncalibrated = self._uncalibrated_in_group(group.layers)
            if uncalibrated:
                # All of the group or none of it: flipping the calibrated layers and
                # leaving the rest at scale 1 is the mixed geometry this exists to
                # prevent. The refusal names what is missing, because a button press
                # with no visible effect and no explanation is its own defect.
                self._notify(f"{self._uncalibrated_refusal(group.name, uncalibrated)} Nothing was changed.")
                self._update_layer_state_label()
                return

        try:
            changed, rescaled = self._apply_coordinate_mode(group.layers, physical=physical, recipes=False)
        except _CoordinateChangeFailed as failure:
            # The preflight said every layer of this group could take the change and one
            # of them then could not. Nothing is left half done, so the sentence says so.
            self._notify(f"{failure.sentence(group.name)} Nothing was changed.")
            _suppressed(f"set '{group.name}' to {failure.mode_name}", failure.cause)
            self._update_layer_state_label()
            return

        # Named for what it is. "target" reads like a path, and a scan for paths leaking
        # into user-facing strings has to be able to tell them apart.
        mode_name = "physical µm" if physical else "pixel (1, 1, 1)"
        self._notify(f"Set {changed} layer(s) from {group.name} to {mode_name} scale.")
        if rescaled:
            self._refit_view_keeping_angles()
        # The state line above these buttons describes the group, and nothing here
        # changed the selection -- only the scales in it. Refreshed explicitly, or it
        # keeps reporting what the layers were before the click.
        self._update_layer_state_label()

    def _apply_coordinate_mode(self, layers: list, *, physical: bool, recipes: bool) -> tuple[int, int]:
        """Put a whole group into one coordinate mode, or leave it exactly as it was.

        THE PREFLIGHT IS NOT ENOUGH. `_untransformable_in_group` refuses a group it can
        see will fail, before anything moves. What it cannot close is a failure that
        arrives DURING the loop, after it has already said yes, which would leave one
        layer moved and another not, with its recorded mode and its recipe rewritten to
        match -- mixed geometry under a global label.

        So the loop is a transaction. Every layer's scale, recorded mode and recipe are
        taken before it is touched, and anything that raises unwinds all three for every
        layer already done, newest first, before the failure is re-raised as
        `_CoordinateChangeFailed` naming the layer and the direction. Each undo is
        suppressed on its own, because a rollback that gives up half way is the outcome
        it exists to prevent, and the caller needs a sentence either way.

        THE FAILING LAYER IS IN THE UNDO LIST TOO, recorded before its own assignment
        rather than after: napari's scale setter writes the transform and THEN
        re-slices, so a layer that raises can come out of the assignment already moved.

        Returns (layers set, layers whose scale actually moved). The second is what
        decides whether the view has to be refitted: re-applying the mode a group is
        already in moves nothing.

        Args:
            layers: the whole group, already preflighted.
            physical: True for microns, False for pixel coordinates.
            recipes: whether to carry the change into the registry's recipes, which the
                Update door does and the px/µm buttons do not.
        """
        mode = "physical" if physical else "pixel"
        dims = getattr(self.viewer, "dims", None)
        step_before = None
        with contextlib.suppress(Exception):
            step_before = None if dims is None else tuple(int(value) for value in dims.current_step)
        undo: list[tuple] = []
        rescaled = 0
        failed_on = None
        try:
            for layer in layers:
                failed_on = layer
                stored = tuple((getattr(layer, "metadata", {}) or {}).get("physical_scale") or ())
                ndim = int(getattr(layer, "ndim", 0))
                # Every axis is known to be calibrated by now, so a None here can
                # only be T or a sample axis, which have no physical size at all
                # and belong at 1 in either mode.
                target = tuple(1.0 if size is None else float(size) for size in stored) if physical else (1.0,) * ndim
                # Not `... or ()`: `layer.scale` is a numpy array and its truth
                # value raises for more than one element.
                current = getattr(layer, "scale", None)
                was_scale = () if current is None else tuple(float(value) for value in current)
                record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
                was_mode = record.get("coordinate_mode") if isinstance(record, dict) else None
                was_recipe = registry.recipe_of(self.viewer, layer) if recipes else None
                undo.append((layer, was_scale, was_mode, was_recipe))

                layer.scale = target
                self._record_coordinate_mode(layer, mode)
                if recipes and was_recipe is not None:
                    registry.note_recipe(
                        self.viewer,
                        layer,
                        replace(was_recipe, coordinate_mode=mode, scale=tuple(float(v) for v in layer.scale)),
                    )
                rescaled += int(was_scale != target)
        except Exception as exc:
            for layer, was_scale, was_mode, was_recipe in reversed(undo):
                with contextlib.suppress(Exception):
                    if was_scale:
                        layer.scale = was_scale
                with contextlib.suppress(Exception):
                    if was_mode is not None:
                        self._record_coordinate_mode(layer, was_mode)
                with contextlib.suppress(Exception):
                    if recipes and was_recipe is not None:
                        registry.note_recipe(self.viewer, layer, was_recipe)
            self._restore_slider(dims, step_before)
            raise _CoordinateChangeFailed(str(getattr(failed_on, "name", "?")), physical, exc) from exc
        self._restore_slider(dims, step_before)
        return len(undo), rescaled

    @staticmethod
    def _restore_slider(dims, step: tuple[int, ...] | None) -> None:
        """Put napari's sliders back on the planes they were showing.

        A scale change keeps napari's WORLD position. Z index 1 at scale 1 is world
        1.0, and at a Z step of 0.5 world 1.0 is index 2, so every change moves the
        sliders and napari answers an empty slice at the index it lands on: the canvas
        goes black under a correct ruler until a slider is moved by hand (napari 0.7.0,
        0.9.0, through both doors). The slider index is a data index and it is the
        plane the user was looking at, so it is put back.

        Only when the count of sliders is what it was: an Update that adds a first
        layer changes it, and a step of the wrong length is not a plane.
        """
        if dims is None or step is None:
            return
        with contextlib.suppress(Exception):
            if len(step) == int(dims.ndim) and tuple(int(value) for value in dims.current_step) != step:
                dims.current_step = step

    @staticmethod
    def _untransformable_in_group(layers: list) -> list[tuple[str, str]]:
        """Layers of a group whose scale cannot be set at all, and why.

        Asked BEFORE any layer of the group is moved, because the transform is a
        whole-group act and a loop that discovers the answer on its fourth layer has
        already moved three. Two states reach it:

        * ``layer.data.resize(refcheck=False)`` keeps the array OBJECT, so
          ``registry.data_replaced`` answers False and the plan does not hold the group
          back, and ``layer.ndim`` is unchanged, so nothing this plugin reads off the
          layer says the array no longer matches it. Assigning ANY scale then re-slices
          the array with ``layer.ndim`` indices and raises IndexError out of napari's
          own slicer, in both coordinate directions, so this check is not conditional
          on which way the press is going.
        * a stored ``physical_scale`` that is not the layer's own length. The transform
          loop would skip such a layer in silence -- no scale, no coordinate mode, no
          recipe -- and leave the difference offering the same press for ever while the
          REST of the group moved around it.

        The question about the array is ``ndim`` and not ``shape``, because that is the
        question the failure turns on: a resize that keeps the number of dimensions
        leaves the assignment working, and numpy refuses every resize that would
        reallocate while napari holds a view. An array that reports no ``ndim`` at all
        is not evidence of a mismatch and is left alone.

        AN RGB LAYER IS ONE AXIS WIDER THAN IT IS, BY DESIGN, and a check that does not
        allow for it refuses every one of them. ``Image(rgb=True)`` keeps the colour
        axis out of ``ndim`` and out of ``scale``, so a healthy ``(3, 8, 8, 3)`` RGB
        layer reports ``ndim`` 3 against an array of 4 and takes
        ``layer.scale = (2.0, 0.5, 0.5)``. The allowance is what the layer itself says
        it is, so a resized RGB layer is still caught.
        """
        blocked: list[tuple[str, str]] = []
        for layer in layers:
            name = str(getattr(layer, "name", "?"))
            ndim = int(getattr(layer, "ndim", 0))
            stored = tuple((getattr(layer, "metadata", {}) or {}).get("physical_scale") or ())
            if not stored or len(stored) != ndim:
                blocked.append(
                    (name, f"its stored voxel size has {len(stored)} value(s) for a {ndim}-dimensional layer")
                )
                continue
            expected = ndim + 1 if getattr(layer, "rgb", False) else ndim
            data_ndim = getattr(getattr(layer, "data", None), "ndim", None)
            if isinstance(data_ndim, int) and data_ndim != expected:
                blocked.append(
                    (name, f"its array is {data_ndim}-dimensional where a {ndim}-dimensional layer needs {expected}")
                )
        return blocked

    @staticmethod
    def _untransformable_refusal(group_name: str, physical: bool, blocked: list[tuple[str, str]]) -> str:
        """Why a group cannot change coordinate mode, in the wording both routes use.

        Beside :meth:`_uncalibrated_refusal` and for the same reason: two controls flip
        a group's coordinate mode, and one sentence is what stops them drifting into
        two answers to one question.
        """
        detail = ", ".join(f"{name} ({reason})" for name, reason in blocked[:4])
        more = f" and {len(blocked) - 4} more" if len(blocked) > 4 else ""
        where = "µm" if physical else "pixel coordinates"
        return (
            f"Not switching {group_name} to {where}: {detail}{more}. "
            "The coordinate mode is applied to the whole file at once, so moving the rest would leave "
            "the group with some layers in µm and others in pixels, which is a wrong geometry rather "
            "than a partial one."
        )

    @staticmethod
    def _uncalibrated_refusal(group_name: str, uncalibrated: list[tuple[str, list[str]]]) -> str:
        """Why a group cannot go to microns, in the one wording both routes use.

        Two controls flip a group's coordinate mode, the µm button and the units radio
        through Update. One sentence, so the two cannot drift into disagreement.

        THE REASON ONLY, AND NOT WHAT THE PRESS DID. "Nothing was changed" is true of a
        button that does one thing and false of a commit that has already added,
        swapped and removed, so each caller adds its own last clause.
        """
        detail = ", ".join(f"{name} ({'/'.join(axes)})" for name, axes in uncalibrated[:4])
        more = f" and {len(uncalibrated) - 4} more" if len(uncalibrated) > 4 else ""
        return (
            f"Not switching {group_name} to µm: {detail}{more} "
            f"{'has' if len(uncalibrated) == 1 else 'have'} no calibration on every spatial axis. "
            "Applying microns to the rest would leave the group with one axis in pixels and the "
            "others in microns, which is a wrong geometry rather than a partial one."
        )

    @staticmethod
    def _uncalibrated_in_group(layers: list) -> list[tuple[str, list[str]]]:
        """Layers of a group with a spatial axis the file never measured.

        Every spatial axis the layer has, not only the ones on screen. A Z that is
        uncalibrated does no harm while the view is 2D and produces a wrong geometry
        the moment it is not, so the answer must not depend on which axes happen to be
        displayed.

        None on T, or on a sample axis, is not a gap: those axes have no physical size
        at all and belong at 1 in any coordinate mode.
        """
        found: list[tuple[str, list[str]]] = []
        for layer in layers:
            stored = tuple((getattr(layer, "metadata", {}) or {}).get("physical_scale") or ())
            ndim = int(getattr(layer, "ndim", 0))
            if not stored or len(stored) != ndim:
                continue
            axes = tuple(getattr(layer, "axis_labels", None) or ())
            if len(axes) == ndim:
                missing = [
                    str(ax) for ax, size in zip(axes, stored, strict=True) if size is None and ax in _SPATIAL_AXES
                ]
            else:
                # No usable labels, so nothing can tell an uncalibrated spatial axis
                # from an axis with no physical size. Refusing is the safe way round.
                missing = [str(i) for i, size in enumerate(stored) if size is None]
            if missing:
                found.append((str(getattr(layer, "name", "?")), missing))
        return found

    @staticmethod
    def _record_coordinate_mode(layer, mode: str) -> None:
        """Write the coordinate mode a layer is now in, on the layer.

        Stored rather than inferred. A file calibrated at exactly 1.0 µm per voxel
        applies a scale of all ones, which is indistinguishable from pixel coordinates
        by arithmetic, so anything reading the numbers back calls a genuinely
        micron-calibrated file pixels.
        """
        metadata = dict(getattr(layer, "metadata", {}) or {})
        record = metadata.get(METADATA_KEY)
        if not isinstance(record, dict):
            return
        record = dict(record)
        record["coordinate_mode"] = mode
        metadata[METADATA_KEY] = record
        layer.metadata = metadata

    def _annotation_layers(self) -> list:
        """Layers in the viewer that a user drew, rather than ones this plugin loaded.

        All six kinds napari has: Labels, Points, Shapes, Tracks, Vectors and Surface.
        Each reports its own name through ``_type_string``, and Image is the only layer
        type the set leaves out.
        """
        return [layer for layer in self._all_layers() if _layer_kind(layer) in _ANNOTATION_KINDS]

    def _refresh_annotation_warning(self, event=None) -> None:  # noqa: ARG002 - signal signature
        if self._batching:
            return
        self._refresh_annotation_warning_now()

    def _refresh_annotation_warning_now(self) -> None:
        """Say that annotations exist and are not moved with the images.

        Deliberately not a refusal and deliberately not a claim. With several positions
        loaded there is no decidable answer to which image a mask belongs to, so the
        plugin never touches a layer it did not load and never pretends to know which
        annotation goes with which image. What it can say is the part that is certainly
        true: these layers are not transformed with ND2 images, so changing the
        coordinate mode may pull apart a pair that does belong together.

        Neither direction is exempt. An annotation drawn while the image was in microns
        is stored in its own data space at scale 1, which is a micron position, so
        returning the image to pixels moves it out from under the annotation just as
        the other direction does.
        """
        drawn = self._annotation_layers()
        if not drawn:
            self._annotation_warning.show_message("")
            return
        count = len(drawn)
        kinds = sorted({_layer_kind(layer) for layer in drawn})
        self._annotation_warning.show_message(
            f"{count} annotation layer{'s' if count != 1 else ''} ({', '.join(kinds)}) "
            f"{'are' if count != 1 else 'is'} not transformed with ND2 images. Changing the "
            "coordinate mode may misalign annotations that belong to one."
        )

    def _all_layers(self) -> list:
        """Every layer in the viewer, or an empty list if it will not say."""
        try:
            return list(self.viewer.layers)
        except (AttributeError, TypeError) as exc:
            _suppressed("read the viewer's layer list", exc)
            return []

    def _refit_view_keeping_angles(self) -> None:
        """Bring the layers back into frame after their scale changed, facing the same way.

        The switch is anisotropic: on a typical stack Z is scaled by 2.0 while Y and X
        are scaled by 0.5. There is no single factor to multiply the camera's zoom by,
        and what fits on screen depends on the angles it is seen from, so the extents
        are refitted rather than guessed at. The angles are put back afterwards because
        ``reset_view`` also straightens the camera, and a volume seen face-on shows no
        Z stretch at all, which is the thing the switch just changed.

        Skipped when nothing changed, so the direction that is already applied does not
        move the view. Nothing here touches the selection.
        """
        camera = getattr(self.viewer, "camera", None)
        reset = getattr(self.viewer, "reset_view", None)
        if camera is None or not callable(reset):
            return
        angles = getattr(camera, "angles", None)
        reset()
        if angles is not None:
            camera.angles = tuple(angles)

    def _notify(self, message: str) -> None:
        """Say it on screen where there is one, and in the log either way.

        Notifications need napari's Qt layer, which is absent in scripts and in tests,
        and outside it ``show_info`` prints nothing on either stream. The log line is
        what a script has to read.

        A message that cannot be shown is still not worth failing a load over.
        """
        logger.info("napari-nd2: %s", message)
        with contextlib.suppress(Exception):
            show_info(message)

    def _set_all_channels(self, checked: bool) -> None:
        """Tick or untick every channel. All means all."""
        for cb in self._channel_checkboxes:
            cb.setChecked(checked)
        self._update_result_shape_labels()

    def _untick_blank_channels(self) -> None:
        """Untick channels whose name reads blank. One shot, like All and None.

        A button rather than a checkbox: a persistent state would argue with the tick
        boxes underneath it, where All re-ticks the blanks. A button does one thing at
        the moment it is pressed and then has no opinion.
        """
        for index in _blank_channel_indices_from_names(self._channel_names):
            if index < len(self._channel_checkboxes):
                self._channel_checkboxes[index].setChecked(False)
        self._update_result_shape_labels()

    def _set_all_positions(self, checked: bool) -> None:
        """Tick or untick every position."""
        for cb in self._position_checkboxes:
            cb.setChecked(checked)
        self._update_result_shape_labels()

    def _rebuild_position_checkboxes(self) -> None:
        while self._positions_layout.count():
            item = self._positions_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._position_checkboxes.clear()

        p_count = self._position_count()
        for i in range(p_count):
            label = self._position_names[i] if i < len(self._position_names) else f"pos{i}"
            cb = QCheckBox(label)
            # Only the first position when there is a choice. Loading all of them stacks
            # every position on the same spot, which is a pile rather than a picture;
            # All is one click away.
            cb.setChecked(p_count == 1 or i == 0)
            cb.stateChanged.connect(self._update_result_shape_labels)
            self._positions_layout.addWidget(cb, i // self.LIST_COLUMNS, i % self.LIST_COLUMNS)
            self._position_checkboxes.append(cb)
        self._fit_list_area(self._positions_scroll, p_count)

    def _rebuild_channel_checkboxes(self, *, ticked: tuple[int, ...] | None = None) -> None:
        while self._channels_layout.count():
            item = self._channels_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._channel_checkboxes.clear()

        c_count = self._channel_count()
        # The same labels the layers get, so a user looking at four rows called Blank
        # can tell which box produced which layer.
        labels = channel_labels(list(self._channel_names))
        for i in range(c_count):
            cb = QCheckBox(labels[i] if i < len(labels) else f"ch{i}")
            cb.setChecked(True)
            cb.toggled.connect(self._update_result_shape_labels)
            self._channels_layout.addWidget(cb, i // self.LIST_COLUMNS, i % self.LIST_COLUMNS)
            self._channel_checkboxes.append(cb)

        if ticked is None:
            # Nobody said which are loaded, so this is a file being described rather
            # than one already on screen. The panel's own default is the same as the
            # reader's: everything but the blank-looking channels.
            self._apply_blank_visibility()
        else:
            for index, box in enumerate(self._channel_checkboxes):
                box.setChecked(index in ticked)
        self._fit_list_area(self._channels_scroll, c_count)

    def _channel_count(self) -> int:
        if "C" not in self._sizes:
            return 1
        return int(self._sizes["C"])

    def _position_count(self) -> int:
        if "P" not in self._sizes:
            return 1
        return int(self._sizes["P"])

    def _selected_positions(self) -> list[int]:
        if not self._position_checkboxes:
            return [0]
        return [i for i, cb in enumerate(self._position_checkboxes) if cb.isChecked()]

    def _split_channels(self, data: np.ndarray, axes: list[str]) -> list[np.ndarray]:
        if "C" not in axes:
            return [data]
        c_idx = axes.index("C")
        return [np.take(data, c, axis=c_idx) for c in range(data.shape[c_idx])]

    def _position_channel_arrays_from_data(
        self, data: np.ndarray | da.Array, axes: list[str]
    ) -> tuple[dict[int, list[np.ndarray | da.Array]], list[str]]:
        """Split data into per-position lists of single-channel arrays.

        The P and C axes are indexed by name (via ``axes.index``) rather than by
        position -- ND2's canonical order interleaves C between Z and Y (e.g.
        ``TZCYX``), so a fixed offset would slice the wrong axis. Also returns the
        remaining axis order, which is the per-layer array's own axis order and is
        what downstream zoom factors align to. It still contains the RGB sample
        axis ``S`` when the file has one, because that axis is part of the array
        even though it is not a layer dimension.
        """
        arrays: dict[int, list[np.ndarray | da.Array]] = {}
        if "P" in axes:
            p_idx = axes.index("P")
            pos_axes = axes[:p_idx] + axes[p_idx + 1 :]
            for pos in range(data.shape[p_idx]):
                pos_data = np.take(data, pos, axis=p_idx)
                arrays[pos] = self._split_channels(pos_data, pos_axes)
            axes_wo_pc = [ax for ax in pos_axes if ax != "C"]
            return arrays, axes_wo_pc

        arrays[0] = self._split_channels(data, axes)
        axes_wo_pc = [ax for ax in axes if ax not in {"P", "C"}]
        return arrays, axes_wo_pc

    def _apply_blank_visibility(self) -> None:
        """Untick blank-looking channels once, when a file is first read.

        Same rule as the reader, and the same exception, read from the same
        flag: when every channel reads blank the name rule has nothing to say,
        so everything stays ticked and a drop and the panel start from the same
        selection. `_ALL_BLANK_LOADS_EVERY_CHANNEL` is where that is decided.
        """
        if not self._channel_checkboxes:
            return
        count = len(self._channel_checkboxes)
        blanks = {index for index in _blank_channel_indices_from_names(self._channel_names) if index < count}
        if len(blanks) >= count and _ALL_BLANK_LOADS_EVERY_CHANNEL:
            return
        self._untick_blank_channels()

    def _selected_channels(self) -> list[int]:
        if not self._channel_checkboxes:
            return []
        return [i for i, cb in enumerate(self._channel_checkboxes) if cb.isChecked()]

    def _interp_order(self, combo: QComboBox) -> int:
        text = combo.currentText().lower()
        if "nearest" in text:
            return 0
        if "cubic" in text:
            return 3
        return 1

    def _isotropic_zoom(self, axes: list[str], shape: tuple[int, ...], *, refuse: bool = True) -> list[float]:
        """Per-axis zoom that makes voxels approximately cubic, by upsampling to the finest.

        Approximately, because the output shape is an integer: rounding
        ``n * size / min_size`` leaves a residual anisotropy that no choice of
        factors removes. What the load reports afterwards is the spacing it
        actually achieved, not the cubic one it aimed at.

        All factors are >= 1, so the array only grows -- coarse axes are
        interpolated up, never downsampled. Returns all ones when the radio is
        off, when there are no spatial axes, or when any spatial axis is
        uncalibrated.

        That last case is the important one. The factors are ratios between voxel
        sizes, so a single unknown axis would otherwise be compared against a
        placeholder and produce a large, entirely invented resize.
        """
        zoom_factors = [1.0] * len(axes)
        spatial_axes = [ax for ax in ["Z", "Y", "X"] if ax in axes]
        if not spatial_axes or not self._resample_iso_radio.isChecked():
            return zoom_factors

        if _uncalibrated_axes(self._voxel_um, spatial_axes):
            return zoom_factors

        sizes = [float(self._voxel_um[ax]) for ax in spatial_axes]
        min_voxel = min(sizes)
        for ax, size in zip(spatial_axes, sizes, strict=True):
            index = axes.index(ax)
            samples = int(shape[index]) if index < len(shape) else 1
            if samples <= 1:
                continue
            # Aim at the sample count that makes the *achieved* spacing cubic,
            # which is 1 + (n-1) * ratio rather than n * ratio. Under endpoint
            # alignment the outermost centres do not move, so it is the n-1 gaps
            # between them that scale, not the n samples. Targeting n * ratio
            # leaves the coarse axis systematically finer than the fine one --
            # 4 planes at 2 um against 1 um pixels land at 0.857 um, not 1 um.
            target = max(2, round(1 + (samples - 1) * size / min_voxel))
            zoom_factors[index] = target / float(samples)
        return self._without_degenerate_axes(zoom_factors, shape) if refuse else zoom_factors

    @staticmethod
    def _without_degenerate_axes(zoom_factors: list[float], shape: tuple[int, ...]) -> list[float]:
        """Drop the resample on any axis whose resulting spacing could not be stated.

        A single-sample axis has no extent to preserve, and an axis driven down
        to a single sample gives up the extent it had. Both leave the reported
        voxel size undefined, so the axis keeps its own resolution rather than
        being resized to a size that would then have to be guessed at.

        Pure, because it runs on every keystroke through ``_estimate_data_bytes``.
        ``_degenerate_axis_note`` is what turns the same refusal into words.
        """
        if len(shape) != len(zoom_factors):
            return zoom_factors
        safe = list(zoom_factors)
        for index in degenerate_axes(tuple(shape), zoom_factors):
            safe[index] = 1.0
        return safe

    def _degenerate_axis_note(self, axes: list[str], shape: tuple[int, ...]) -> str:
        """Name the axes the resample refuses, or ``""`` when it refuses none.

        Said out loud for the same reason the RAM guard says its own skip: a
        result shape that quietly differs from the one on screen is worse than a
        resample that did not happen.
        """
        if not self._resample_iso_radio.isChecked() and not self._resample_custom_radio.isChecked():
            return ""
        requested = self._requested_zoom(axes, shape)
        refused = [axes[index] for index in degenerate_axes(tuple(shape), requested) if index < len(axes)]
        # A spatial axis that already holds one sample never gets a factor at all,
        # so the check above cannot see it. It is refused for the same reason and
        # deserves the same sentence.
        refused += [
            ax
            for index, ax in enumerate(axes)
            if ax in {"Z", "Y", "X"} and index < len(shape) and int(shape[index]) == 1 and ax not in refused
        ]
        if not refused:
            return ""
        one = len(refused) == 1
        return (
            f"{'/'.join(refused)} {'is' if one else 'are'} left unresampled: an axis of one sample has "
            "no extent, so no voxel size describes the result. The other axes are resampled as asked."
        )

    def _requested_zoom(self, axes: list[str], shape: tuple[int, ...]) -> list[float]:
        """The zoom this file and these settings ask for, before any axis is refused."""
        if self._resample_custom_radio.isChecked():
            return self._manual_zoom(tuple(shape), axes, refuse=False)
        return self._isotropic_zoom(axes, tuple(shape), refuse=False)

    def _isotropic_skip_reason(self, axes: list[str]) -> str:
        """Why isotropic resampling will not run, or ``""`` if it will."""
        if not self._resample_iso_radio.isChecked():
            return ""
        spatial_axes = [ax for ax in ["Z", "Y", "X"] if ax in axes]
        unknown = _uncalibrated_axes(self._voxel_um, spatial_axes)
        if not unknown:
            return ""
        return (
            f"Isotropic resampling skipped: the file has no {'/'.join(unknown)} "
            "calibration, and a resize factor cannot be derived without it."
        )

    def _zoom_with_ram_guard(
        self,
        arr: np.ndarray,
        zoom_factors: list[float],
        order: int,
        stage: str,
    ) -> tuple[np.ndarray, list[float]]:
        """Apply scipy zoom only if the result fits in RAM.

        Args:
            arr: Input array to resample.
            zoom_factors: Per-axis zoom factors aligned to ``arr``'s axes.
            order: Interpolation order for ``scipy.ndimage.zoom``.
            stage: Human-readable resampling stage name for the warning message.

        Returns:
            A tuple of the (possibly resampled) array and the per-axis factor the
            resample actually realised -- all ``1.0`` if the resize was skipped,
            so the caller's scale computation stays consistent with the pixels.

            That factor is ``(out-1)/(in-1)``, read off the achieved shape, and
            not the requested ``out/in``. ``scipy.ndimage.zoom`` at the default
            ``grid_mode=False`` holds the outermost sample centres in place, so
            the requested factor describes a resample scipy did not perform.
            Dividing a voxel size by it stretches every upsampled axis: four
            samples 2 um apart resampled to eight still span 6 um, so the spacing
            is 6/7 um and calling it 1 um claims a 7 um object.
        """
        if not any(abs(z - 1.0) > 1e-12 for z in zoom_factors):
            return arr, [1.0] * len(zoom_factors)

        output_shape = shape_after_zoom(tuple(arr.shape), zoom_factors)
        estimated_bytes = estimate_nbytes(output_shape, arr.dtype)
        free = available_ram_bytes()
        # No reading of free memory means no threshold to test against, so the
        # resample goes ahead. Only a forced eager load reaches here in that
        # state, and forcing eager is already a decision to spend the memory.
        if free is not None and estimated_bytes > int(0.8 * free):
            message = (
                f"{stage} skipped: it would need "
                f"{self._format_bytes(estimated_bytes)}, more than the "
                f"{self._format_bytes(free)} available. "
                "The data was loaded unresampled."
            )
            self._resample_warning_label.setText(message)
            # Skipping quietly would leave the user believing the array is
            # isotropic when it is not, which is worse than not resampling.
            self._notify(message)
            return arr, [1.0] * len(zoom_factors)

        resampled = zoom(arr, zoom_factors, order=order)
        return resampled, centre_to_centre_factors(tuple(arr.shape), tuple(resampled.shape))

    def _manual_zoom(self, shape: tuple[int, ...], axes: list[str], *, refuse: bool = True) -> list[float]:
        zoom_factors = [1.0] * len(shape)
        if not self._resample_custom_radio.isChecked():
            return zoom_factors

        targets = {
            "Z": self._target_z_spin.value(),
            "Y": self._target_y_spin.value(),
            "X": self._target_x_spin.value(),
        }
        for axis in ["Z", "Y", "X"]:
            if axis not in axes:
                continue
            idx = axes.index(axis)
            current = max(1, int(shape[idx]))
            target = max(1, int(targets[axis]))
            zoom_factors[idx] = target / float(current)
        return self._without_degenerate_axes(zoom_factors, shape) if refuse else zoom_factors

    def _set_manual_targets_from_iso_shape(self) -> None:
        base = self._preview_output_shape()
        if not base:
            return
        axes_wo_pc = self._array_axes()
        if not axes_wo_pc:
            return
        axis_to_spin = {
            "Z": self._target_z_spin,
            "Y": self._target_y_spin,
            "X": self._target_x_spin,
        }
        for axis in ["Z", "Y", "X"]:
            spin = axis_to_spin[axis]
            if axis in axes_wo_pc:
                spin.setEnabled(True)
                spin.blockSignals(True)
                spin.setValue(int(base[axes_wo_pc.index(axis)]))
                spin.blockSignals(False)
            else:
                spin.setEnabled(False)
                spin.blockSignals(True)
                spin.setValue(1)
                spin.blockSignals(False)

    def _on_manual_target_changed(self) -> None:
        sender = self.sender()
        if not isinstance(sender, QSpinBox):
            self._update_result_shape_labels()
            return
        if self._keep_ratio_checkbox.isChecked():
            self._sync_manual_targets_with_ratio(sender)
        self._update_result_shape_labels()

    def _sync_manual_targets_with_ratio(self, changed_spin: QSpinBox) -> None:
        base = self._preview_output_shape()
        if not base:
            return
        axes_wo_pc = self._array_axes()
        if not axes_wo_pc:
            return
        spin_for_axis = {
            "Z": self._target_z_spin,
            "Y": self._target_y_spin,
            "X": self._target_x_spin,
        }
        axis_for_spin = {v: k for k, v in spin_for_axis.items()}
        changed_axis = axis_for_spin.get(changed_spin)
        if changed_axis is None or changed_axis not in axes_wo_pc:
            return

        base_changed = max(1, int(base[axes_wo_pc.index(changed_axis)]))
        ratio = changed_spin.value() / float(base_changed)

        for axis in ["Z", "Y", "X"]:
            if axis == changed_axis or axis not in axes_wo_pc:
                continue
            base_size = max(1, base[axes_wo_pc.index(axis)])
            target = max(1, round(base_size * ratio))
            spin = spin_for_axis[axis]
            spin.blockSignals(True)
            spin.setValue(target)
            spin.blockSignals(False)

    def _preview_output_shape(self) -> tuple[int, ...]:
        """Shape after isotropic resampling, before manual reshape. ``()`` if unknown."""
        if not self._sizes or not self._axes:
            return ()

        axes_wo_pc = self._array_axes()
        if not axes_wo_pc:
            return ()

        if not self._selected_positions() or not self._selected_channels():
            return ()

        base_shape = tuple(int(self._sizes[ax]) for ax in axes_wo_pc)
        return shape_after_zoom(base_shape, self._isotropic_zoom(axes_wo_pc, base_shape))

    def _isotropic_preview_text(self, iso_shape: tuple[int, ...]) -> str:
        """Describe what isotropic resampling will do, including what it will cost.

        Upsampling to cubic voxels can multiply the array size several-fold, and a
        bare output shape does not make that obvious. Showing the per-axis factor
        and the before/after memory next to it means the cost is visible before the
        load rather than discovered during it.
        """
        if not iso_shape:
            return "-"

        axes_wo_pc = self._array_axes()
        base_shape = tuple(int(self._sizes[ax]) for ax in axes_wo_pc)
        if base_shape == tuple(iso_shape):
            reason = " ".join(
                note
                for note in (
                    self._isotropic_skip_reason(axes_wo_pc),
                    self._degenerate_axis_note(axes_wo_pc, base_shape),
                )
                if note
            )
            return f"{iso_shape}  ({reason})" if reason else str(iso_shape)

        grew = [
            f"{ax} {before} -> {after}"
            for ax, before, after in zip(axes_wo_pc, base_shape, iso_shape, strict=True)
            if before != after
        ]
        before_bytes = estimate_nbytes(base_shape, self._dtype)
        after_bytes = estimate_nbytes(tuple(iso_shape), self._dtype)
        achieved = self._achieved_spacing_text(axes_wo_pc, base_shape, tuple(iso_shape))
        return (
            f"{iso_shape}  ({', '.join(grew)};  "
            f"{before_bytes / 1024**3:.2f} GB -> {after_bytes / 1024**3:.2f} GB per layer)"
            f"{achieved}"
        )

    def _achieved_spacing_text(
        self,
        axes: list[str],
        base_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
    ) -> str:
        """Say the voxel spacing the resample lands on, per spatial axis.

        Output shapes are integers, so an isotropic resample reaches cubic voxels
        only when the ratios happen to divide. Quoting the spacing it did reach
        is the difference between "approximately isotropic" as a hedge and as a
        statement anyone can check.
        """
        factors = centre_to_centre_factors(base_shape, output_shape)
        parts = [
            f"{ax} {_format_voxel(_scaled_voxel(self._voxel_um[ax], factors[axes.index(ax)]))}"
            for ax in ("Z", "Y", "X")
            if ax in axes and self._voxel_um.get(ax) is not None
        ]
        return f";  approximately isotropic at {', '.join(parts)}" if parts else ""

    def _update_result_shape_labels(self) -> None:
        """Rewrite everything derived from the resolved strategy, in one place.

        Silent while the panel is being hydrated from an entry. Switching files
        shows a different file and does nothing else, and this is the funnel
        every control change reaches, so this is where "does nothing else" is
        enforced rather than in each caller.

        The enabled state of the resampling group, the result shape, the strategy
        sentence and the summary all come from the same ``resolve_strategy``
        call, so they cannot disagree with each other on screen.
        """
        if self._hydrating:
            return
        strategy = self.resolve_strategy()
        mode = strategy.mode
        self._pending_auto_mode = mode
        self._sync_resampling_enabled(mode)
        self._strategy_label.setText(strategy.reason)
        self._update_units_label()

        axes_wo_pc = self._array_axes()
        raw = tuple(int(self._sizes[ax]) for ax in axes_wo_pc) if axes_wo_pc and self._sizes else ()

        if mode == "lazy":
            # Lazy loads hand the raw per-channel array to napari and skip
            # resampling, so the result is the file's own shape.
            self._result_shape_label.setText(f"{raw}  (lazy loads are not resampled)" if raw else "-")
        else:
            iso_shape = self._preview_output_shape()
            if not iso_shape:
                self._result_shape_label.setText("-")
            elif self._resample_iso_radio.isChecked():
                self._result_shape_label.setText(self._isotropic_preview_text(iso_shape))
            elif self._resample_custom_radio.isChecked():
                manual_zoom = self._manual_zoom(iso_shape, axes_wo_pc)
                self._result_shape_label.setText(str(shape_after_zoom(iso_shape, manual_zoom)))
            else:
                self._result_shape_label.setText(f"{iso_shape}  unchanged")

        self._summary_label.setText(self._summary_text(strategy))
        self._update_volume_warning(strategy)
        self._refresh_update_button()

    #: Fraction of free memory above which the 3D figure is shown as a warning
    #: rather than as one more number in the summary line. A quarter, because
    #: napari holds the computed volume and a texture copy of it while the
    #: machine goes on doing whatever else it was doing, so the pull is not the
    #: whole cost. Below it the figure is still on screen as plain text, in the
    #: memory line and the summary line.
    VOLUME_WARNING_FRACTION = 0.25

    def _volume_pull_bytes(self, strategy: Strategy) -> int:
        """What a switch to 3D would read, for the current selection.

        Zero for an eager load: the array is already in memory, so the display
        mode costs nothing to change. Zero with no Z axis, because there is no
        volume to pull.
        """
        if strategy.mode != "lazy" or not strategy.stack_bytes:
            return 0
        if self._stacks_are_one_volume():
            return strategy.stack_bytes * strategy.layers
        return strategy.stack_bytes

    def _update_volume_warning(self, strategy: Strategy) -> None:
        """Warn when switching to 3D would be expensive, and stay quiet otherwise.

        This line is the only thing between a user and that switch. There is no
        dialog to ask on, because napari connects its own ndisplay callback when
        the viewer is built and runs core callbacks before plugin ones, so the
        read is already under way before a plugin could raise one.

        The threshold is a fraction of free memory rather than a fixed number of
        gigabytes, because 8 GiB is most of a laptop and nothing on a workstation.
        With no reading of free memory there is no threshold to be over, and no
        number is invented for one. The figure then stays in the plain lines
        above, which is where it is anyway.
        """
        pull = self._volume_pull_bytes(strategy)
        free = strategy.free_bytes
        # `not free` and not `free is None`: a machine reporting zero bytes free
        # is over every threshold, and it is also the one value that divides by
        # zero two lines down. There is no share to quote against nothing.
        if not pull or not free or pull <= self.VOLUME_WARNING_FRACTION * free:
            self._volume_warning.show_message("")
            return
        share = pull / free
        self._volume_warning.show_message(
            f"Switching to 3D holds {self._format_bytes(pull)}, which is {share:.0%} of the "
            f"{self._format_bytes(free)} free. napari begins reading the volume as soon as the "
            "display mode changes, so there is nothing to confirm once it is under way."
        )

    def _summary_text(self, strategy: Strategy) -> str:
        """One sentence saying what Load will do, using the same numbers as above."""
        if not self._sizes:
            return "No file selected."
        channels = len(self._selected_channels()) if self._channel_checkboxes else 1
        positions = len(self._selected_positions()) if self._position_checkboxes else 1
        if channels == 0 or positions == 0:
            missing = "channel" if channels == 0 else "position"
            return f"Nothing to load: tick at least one {missing}."

        parts = [f"{channels} channel{'s' if channels != 1 else ''}"]
        if positions > 1 or "P" in self._sizes:
            parts.append(f"{positions} position{'s' if positions != 1 else ''}")
        for axis in ("Z", "T"):
            if axis in self._sizes and int(self._sizes[axis]) > 1:
                parts.append(f"{self._sizes[axis]} {axis}")

        units = "physical µm" if self._units_physical_radio.isChecked() else "pixel units"
        if strategy.mode == "lazy":
            resample = "no resampling"
        elif self._resample_iso_radio.isChecked():
            resample = "isotropic voxels"
        elif self._resample_custom_radio.isChecked():
            resample = "custom shape"
        else:
            resample = "no resampling"

        if strategy.mode == "lazy":
            if not strategy.stack_bytes:
                in_3d = ""
            elif self._stacks_are_one_volume():
                in_3d = f", {self._format_bytes(strategy.stack_bytes * strategy.layers)} in 3D"
            else:
                in_3d = f", {self._format_bytes(strategy.stack_bytes)} per stack in 3D"
            cost = (
                f"{self._format_bytes(strategy.insert_bytes)} to load, "
                f"{self._format_bytes(strategy.plane_bytes)} per plane{in_3d}"
            )
        else:
            cost = f"{self._format_bytes(strategy.eager_bytes)} into RAM"
        held = "Dask" if strategy.mode == "lazy" else "in RAM"
        return f"{' × '.join(parts)}; {strategy.mode} ({held}); {units}; {resample}; {cost}."

    def _update_units_label(self) -> None:
        """Say what the units choice will actually produce for this file."""
        if not self._sizes:
            self._units_label.setText("-")
            return
        if not self._units_physical_radio.isChecked():
            self._units_label.setText("Layers load at scale 1. Labels drawn at scale 1 overlay them exactly.")
            return
        missing = _uncalibrated_axes(self._voxel_um, self._layer_axes())
        if missing:
            # What the load will actually do. Promising microns on the calibrated axes
            # only would describe the mixed geometry the load refuses and snaps back
            # from, which is a load that never happens.
            one = len(missing) == 1
            self._units_label.setText(
                f"{', '.join(missing)} {'is' if one else 'are'} uncalibrated in this file, so it loads in "
                "pixels: micrometres on some axes only would be wrong geometry in 3D."
            )
        else:
            self._units_label.setText("Layers load in µm, so rulers and measurements are correct.")

    def _update_layer_state_label(self, event=None) -> None:  # noqa: ARG002 - signal signature
        if self._batching:
            return
        self._update_layer_state_label_now()

    def _update_layer_state_label_now(self) -> None:
        """Light the segment the resolved group is in, and say what that group is.

        Exactly one segment when the group agrees. Neither when it is mixed, which is
        the state an exclusive button group cannot express and the reason this one is
        not exclusive. A group is loaded in one state, so mixed here means someone
        changed a single layer's scale by hand.
        """
        group = self._resolve_load_group()
        if group.status == "empty":
            self._layer_state_label.setText("No ND2 layers loaded.")
            self._set_unit_segments(None)
            return
        if group.status == "foreign":
            self._layer_state_label.setText("The selected layers were not loaded by this plugin.")
            self._set_unit_segments(None)
            return

        physical, pixels = self._group_unit_counts(group.layers)
        total = len(group.layers)
        if physical and pixels:
            detail = f"{physical} µm, {pixels} px"
        elif physical:
            detail = "µm" if total == 1 else "all µm"
        elif pixels:
            detail = "px" if total == 1 else "all px"
        else:
            detail = "scale unknown"
        edited = self._hand_edited_count(group.layers)
        if edited:
            detail += f", {edited} changed by hand"
        name = self._elide_middle(group.name, max(120, self.PANEL_MIN_WIDTH - 130))
        self._layer_state_label.setText(f"{name}: {total} layer{'s' if total != 1 else ''}, {detail}.")

        settled = None
        if physical and not pixels:
            settled = True
        elif pixels and not physical:
            settled = False
        self._set_unit_segments(settled)
        self._sync_layer_units(group.layers, settled)

    @staticmethod
    def _recorded_mode(layer) -> str | None:
        """The coordinate mode written on ``layer``, or None if it carries none."""
        record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
        mode = record.get("coordinate_mode") if isinstance(record, dict) else None
        return mode if mode in {"pixel", "physical"} else None

    @classmethod
    def _disagrees_with_record(cls, layer) -> bool:
        """Whether this layer's scale is not the one its recorded mode implies.

        Reading the mode off the record rather than off the numbers is what stops a
        file calibrated at exactly 1.0 µm per voxel being called pixels. This is what
        it costs back: with the mode recorded, nothing else notices a scale someone
        changed by hand from the console, and the panel would go on describing a state
        the layer is no longer in.

        A layer with no record, or one carrying no physical scale to compare a micron
        mode against, disagrees with nothing. It is not ours to describe.
        """
        mode = cls._recorded_mode(layer)
        raw = getattr(layer, "scale", None)
        if mode is None or raw is None:
            return False
        actual = tuple(float(value) for value in raw)
        if mode == "pixel":
            return actual != (1.0,) * len(actual)
        stored = tuple((getattr(layer, "metadata", {}) or {}).get("physical_scale") or ())
        if len(stored) != len(actual):
            return False
        return actual != tuple(1.0 if size is None else float(size) for size in stored)

    @staticmethod
    def _group_unit_counts(layers: list) -> tuple[int, int]:
        """(in microns, in pixels) for one load group, from what was recorded.

        The mode is read from the layer's own record, never inferred from its scale. A
        file calibrated at exactly 1.0 µm per voxel loads in microns with a scale of
        all ones, so "every entry is 1.0 therefore pixels" lights the px segment for a
        micron-calibrated file. There is no arithmetic that tells those two apart,
        because they are the same numbers.

        A layer carrying no record, or a record naming neither mode, counts as neither.
        That is not a load of ours.
        """
        physical = pixels = 0
        for layer in layers:
            record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
            mode = record.get("coordinate_mode") if isinstance(record, dict) else None
            if mode == "physical":
                physical += 1
            elif mode == "pixel":
                pixels += 1
        return physical, pixels

    @classmethod
    def _hand_edited_count(cls, layers: list) -> int:
        """How many of these layers hold a scale nobody asked this panel for."""
        return sum(1 for layer in layers if cls._disagrees_with_record(layer))

    def _set_unit_segments(self, physical: bool | None) -> None:
        """Light one segment, or neither when the selection does not agree."""
        for button, lit in ((self._unit_um_button, physical is True), (self._unit_px_button, physical is False)):
            was = button.blockSignals(True)
            button.setChecked(lit)
            button.blockSignals(was)

    def _sync_layer_units(self, layers: list, physical: bool | None) -> None:
        """Tell napari what a load group's layers are measured in.

        Primarily through ``layer.units``, which is where napari 0.8.0 and later read
        it from, and which also drives the dimension sliders and the status-bar
        coordinates on every supported version.

        napari 0.7.x needs a second path. Its scale bar reads ``viewer.scale_bar.unit``
        and ignores layer units, so on 0.7 the bar stays unlabelled while the layers
        say microns. Setting it there is gated on the version rather than tried and
        caught, because on 0.8.0 the same attribute is deprecated: touching it raises a
        DeprecationWarning and changes nothing.

        Left alone when the group is mixed: there is no single right answer then, and a
        scale bar reading µm over pixel-scaled layers is the other half of the problem.
        """
        if physical is None:
            return
        unit = "um" if physical else "pixel"
        relabelled: list = []
        for layer in layers:
            # A layer this plugin did not load is not ours to relabel.
            if not (getattr(layer, "metadata", {}) or {}).get("physical_scale"):
                continue
            # Nor is one whose scale someone has since changed by hand. The mode on the
            # record says what was applied, and that layer is no longer in it, so there
            # is no unit this can state without inventing one.
            if self._disagrees_with_record(layer):
                continue
            ndim = int(layer.ndim)
            axes = tuple(getattr(layer, "axis_labels", None) or ())
            stored = tuple((getattr(layer, "metadata", {}) or {}).get("physical_scale") or ())
            if len(axes) == ndim and len(stored) == ndim:
                # Follow what was recorded, not what the axis is called. Microns belong
                # to axes that have a size in microns: a time axis has none, and
                # neither does a spatial axis the file never calibrated. Keying on the
                # name alone tells napari a Z sitting at scale 1.0 is measured in
                # micrometres.
                units = tuple(
                    unit if ax in _SPATIAL_AXES and size is not None else "pixel"
                    for ax, size in zip(axes, stored, strict=True)
                )
            elif len(axes) == ndim:
                units = tuple(unit if ax in _SPATIAL_AXES else "pixel" for ax in axes)
            else:
                units = tuple([unit] * ndim)
            with contextlib.suppress(Exception):
                # A test double may have no units at all before this writes them.
                before = tuple(str(value) for value in (getattr(layer, "units", None) or ()))
                layer.units = units
                if tuple(str(value) for value in (getattr(layer, "units", None) or ())) != before:
                    relabelled.append(layer)
        self._reslice_with_current_units(relabelled)

        if not _scale_bar_reads_layer_units():
            with contextlib.suppress(Exception):
                self.viewer.scale_bar.unit = unit

    def _reslice_with_current_units(self, layers: list) -> None:
        """Make napari slice these layers again under the units they now carry.

        napari keeps, per layer, the world units it last sliced under, and refreshes
        them only when the dims drive a slice. A change to ``layer.units`` re-slices at
        once, through ``Layer.refresh``, with the stale ones still in that cache, and
        the unit conversion it then applies between the two sends slider step 5 to data
        index 5,000,000 in the micron direction (an empty slice: the canvas goes black)
        and to index 0.000005 in the pixel direction (plane 0, the wrong plane, with
        nothing to say it is). napari 0.7.0, 0.8.0 and 0.9.0, with every scale number
        right.

        The dims' point event is what a slider move sends, and the viewer answers it by
        refreshing every layer's cached world units. It does not re-slice a layer whose
        slice input is unchanged, so each relabelled layer is refreshed afterwards,
        which recomputes its slice under the units it now has.
        """
        if not layers:
            return
        emitter = getattr(getattr(getattr(self.viewer, "dims", None), "events", None), "point", None)
        if callable(emitter):
            with contextlib.suppress(Exception):
                emitter()
        for layer in layers:
            with contextlib.suppress(Exception):
                layer.refresh()

    def _no_one_to_ask(self) -> bool:
        """Whether there is really nobody to put a modal question to.

        ``QApplication.instance() is None`` is not a workable test on its own, and from
        a live widget it is never true: a QWidget cannot be constructed without a
        QApplication, so a branch guarded by it alone is unreachable and a script
        driving this panel walks into a real modal and blocks there for ever.

        Being SHOWN is the part that separates the two. napari shows a dock it adds,
        and a caller driving the widget from a script does not, so a hidden widget is a
        widget nobody is looking at. A user cannot press a button on a dock they cannot
        see, so the case this refuses is not a case anybody is waiting on.

        Wrong in the safe direction if it is ever wrong: answering "nobody" when
        somebody is there refuses the press and says why, which the user can undo.
        Answering "somebody" when nobody is there hangs the process, which they cannot.

        Six modals consult this before raising their dialog, and that is the property
        the guard exists to provide: ``_forget_entry``, ``_browse_file``,
        ``_confirm_eager_over_budget``, ``_confirm_lazy_read_over_budget``,
        ``_confirm_eager_after_lazy_failure`` and ``_confirm_update_peak``. Not
        "first": five of the six run statements before it.
        """
        return QApplication.instance() is None or not self.isVisible()

    def _confirm_eager_over_budget(self) -> bool:
        """Ask before an eager load the machine cannot hold.

        Reached when the RESOLVED mode is eager and the estimate does not fit in
        free memory, which is what ``_forced_eager_over_budget`` decides. An
        explicit Eager is the ordinary route, and Auto reaches it by asking for a
        resample, which only an eager read performs. Plain Auto cannot, because
        its own rule refuses eager above half of free memory, and neither can a
        remembered Auto answer, which is held inside that same band. An unknown
        free-memory figure raises no dialog here, because there is no threshold
        to be over, and Auto answers lazy for that case anyway.

        Modal and blocking on purpose, unlike the 2D/3D warning, which is a line
        of text and not a dialog at all: there is nothing to do while this answer
        is pending, and the alternative is starting a load that ends in the OOM
        killer. `_update_volume_warning` says why the 3D switch cannot be asked
        about.
        """
        strategy = self.resolve_strategy()
        free = "an unknown amount" if strategy.free_bytes is None else self._format_bytes(strategy.free_bytes)
        detail = (
            f"This eager load needs about {self._format_bytes(strategy.eager_bytes)} and only "
            f"{free} is free.\n\n"
            "Loading anyway may exhaust memory. Switch Memory to Auto or Lazy to "
            "load it without holding it all at once."
        )
        if self._no_one_to_ask():
            # No dialog to put the question on, so it is not answered on the caller's
            # behalf. A script driving this widget would otherwise block for ever on a
            # modal nobody can see.
            self._notify(f"Nothing was loaded. {detail}")
            return False
        answer = QMessageBox.warning(
            self,
            "Not enough memory",
            detail,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _lazy_read_over_budget(self) -> bool:
        """The load will be lazy, and what inserting it reads does not fit comfortably.

        The sibling of ``_forced_eager_over_budget`` for the other strategy, and it
        exists because a lazy load is not free at the moment it happens: napari reads a
        display slice per position as it inserts, on the main thread, and on a
        large-plane file with many positions that is gigabytes.

        Compared against HALF of free memory rather than all of it, which is the
        fraction the update admission uses, because the lazy figure is the looser of
        the two bounds. The eager gate above compares against all of free memory
        because Auto's own rule has already refused eager above half, so an explicit
        Eager is the only way to reach it; lazy has no such band in front of it.

        False when free memory is unknown, for the same reason as the eager gate: there
        is no threshold to be over, and a dialog quoting a number nobody measured is
        worse than none.
        """
        free = available_ram_bytes()
        if free is None or self._lazy_failure:
            # Not for the lazy-failure fallback, which has a confirmation of its own --
            # the same exemption `_forced_eager_over_budget` makes, because two dialogs
            # about one press quoting two different numbers is worse than one. It
            # cannot help on the FIRST press of a file that turns out to be unreadable
            # lazily, because the failure is not known until the open.
            return False
        strategy = self.resolve_strategy()
        return strategy.mode == "lazy" and strategy.insert_bytes > self.UPDATE_PEAK_FRACTION * free

    def _confirm_lazy_read_over_budget(self) -> bool:
        """Ask before a lazy load whose insertion reads more than half of free memory.

        Same shape and the same default to Cancel as the eager confirmation, because it
        is the same decision. The sentence differs because the remedy does: nothing
        here holds the file for long, so the way to make it smaller is to tick less of
        it, and "switch to Lazy" is absurd advice to somebody already loading lazily.
        """
        strategy = self.resolve_strategy()
        free = available_ram_bytes()
        free_text = "an unknown amount" if free is None else self._format_bytes(free)
        # The remedy has to be one the user can carry out, and it has to name a lever
        # that MOVES THIS FIGURE. The insertion figure carries both a position and a
        # channel term, so the levers are read off what is ticked rather than off a
        # rule about which axis insertion scales with.
        positions = len(self._selected_positions()) if self._position_checkboxes else 1
        channels = len(self._selected_channels()) if self._channel_checkboxes else 1
        levers = []
        if positions > 1:
            levers.append("positions")
        if channels > 1:
            levers.append("channels")
        remedy = (
            f"Tick fewer {_joined(levers)} to read less."
            if levers
            else "This is one position and one channel, so there is nothing to untick that would "
            "read less. Close something else, or load it anyway and expect the wait."
        )
        detail = (
            f"Putting this selection on screen reads about "
            f"{self._format_bytes(strategy.insert_bytes)} while only {free_text} is free.\n\n"
            f"A lazy load holds far less afterwards, but it does read this much at once to draw the "
            f"first slice of each layer. {remedy}"
        )
        if self._no_one_to_ask():
            self._notify(f"Nothing was loaded. {detail}")
            return False
        answer = QMessageBox.warning(
            self,
            "This may not fit while it loads",
            detail,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _confirm_eager_after_lazy_failure(self, whole_file_bytes: int) -> bool:
        """Ask before reading a whole file that would not open as a Dask array.

        Same shape as ``_confirm_eager_over_budget`` and the same default to Cancel,
        because it is the same decision: memory is about to be spent that nobody asked
        to spend. It differs in the figure it quotes. ``asarray()`` reads every
        position and every channel whatever is ticked, so the number here is the whole
        file rather than ``strategy.eager_bytes``, which describes the selection.

        Raises ``LazyUnavailableError`` where there is no dialog to put the question
        on, rather than answering it on the caller's behalf.
        """
        strategy = self.resolve_strategy()
        free = strategy.free_bytes
        free_text = "free memory could not be read" if free is None else f"{self._format_bytes(free)} is free"
        detail = (
            f"'{Path(self._path).name}' could not be opened as a Dask array: {self._lazy_failure}\n\n"
            f"Reading it eagerly means loading the whole file, every position and channel, "
            f"which is about {self._format_bytes(whole_file_bytes)}. Right now {free_text}."
        )

        if self._no_one_to_ask():
            # Raised rather than answered: a caller driving the widget from a script is
            # the one person able to catch it.
            raise LazyUnavailableError(detail.replace("\n\n", " "))

        answer = QMessageBox.warning(
            self,
            "This file cannot be read lazily",
            f"{detail}\n\nLoad it into memory anyway?",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _load_into_napari(self) -> None:
        """Slot boundary for Load. Nothing may escape from here.

        This is connected to a button, so an exception leaving it unwinds through Qt.
        Inside napari that reaches the notification excepthook and becomes a traceback
        naming no file; outside it, the process aborts with SIGABRT.

        ``LazyUnavailableError`` is deliberately let through: it is raised only where
        there is no dialog to ask on, and a caller who drove the widget from a script
        is the one person able to catch it.
        """
        try:
            self._load_selection()
        except LazyUnavailableError:
            raise
        except Exception as exc:
            self._notify(_describe_file_error(self._path, exc))
            _suppressed(f"load '{Path(self._path).name}'", exc)

    def _load_selection(self) -> None:
        """Load the selected positions and channels as napari image layers.

        The whole selection, as a new group. Update is the other caller of the same
        preparation, and it asks for a subset of the pairs.
        """
        prepared = self._prepare_selection()
        if prepared is None:
            return
        planned, coordinate_mode = prepared
        # One id for everything this press produces. The units control acts on the
        # group, so the layers have to be able to name each other. uuid4, because a
        # counter restarts at 1 on a module reload and collides with ids on live layers.
        load_id = new_load_id()
        added = self._add_planned_layers(planned, load_id, coordinate_mode)
        if added is None:
            return
        self._record_recipes(added, planned, coordinate_mode)
        entry = for_viewer(self.viewer).add(
            self._path, self._snapshot(), self._selection_now(), load_id, viewer=self.viewer
        )
        entry.resolved_memory = "lazy" if all(is_lazy(layer) for layer in added) else "eager"
        entry.applied_pairs = frozenset(entry.loaded_pairs(self.viewer))
        self._check_group_bijection(entry, "loading")
        self._after_load(added)

    def _record_recipes(self, added: list, planned: list[_PlannedLayer], coordinate_mode: str) -> None:
        """Say what each of these layers was built from, now that all of them landed.

        An Open is an apply like any other, and the reader already records one. Without
        this the layers of an Open carry no recipe at all, the difference falls back to
        comparing whether a layer is lazy, and a resample change on them is invisible.

        The strategy is read off the array that was actually built, not resolved again.
        Preparation can fall back to an eager read after a lazy one fails, so asking
        Auto a second time would record what was asked for rather than what is there.
        """
        for layer, spec in zip(added, planned, strict=True):
            registry.note_recipe(
                self.viewer,
                layer,
                self._recipe_for(spec, coordinate_mode, "lazy" if is_lazy(layer) else "eager"),
            )

    def _prepare_selection(
        self, pairs: tuple[tuple[int, int], ...] | None = None, *, already_confirmed: bool = False
    ) -> tuple[list, str] | None:
        """Read and build every layer asked for, while the viewer is untouched.

        Everything expensive or fallible happens here: the open, the change check, the
        compute, the resample, the scale. By the time this returns, the only thing left
        that can fail is napari itself.

        Args:
            pairs: the ``(position, channel)`` pairs to build, in the order they are to
                be added, or None for everything currently ticked. Update passes a
                subset. Load passes None.
            already_confirmed: the caller has asked about this press already, so the
                over-budget dialog here is skipped. Update asks its own question about
                its own figure, and two dialogs about one press quoting two different
                numbers is worse than one.

        Returns:
            ``(planned, coordinate_mode)``, or None when nothing was prepared and the
            reason has already been shown.

        Reads via ``to_dask`` with an eager ``asarray`` fallback. Eager loads run the
        isotropic -> manual resample chain under a RAM guard, while lazy (Dask) loads
        skip all resampling and show the raw per-channel array. Registers every layer
        with the 2D/3D viewer hooks, and leaves the new layers selected so the units
        control reflects them.

        The scale contract, which every resampling path has to satisfy: ``layer.scale``
        is ``(1, ..., 1)`` when the physical-scale toggle is off and
        ``voxel_size / effective_zoom`` when it is on. A resample factor enters
        ``physical_scale`` only, never the applied scale, because labels drawn at scale
        1 must line up with the pixels the layer actually holds -- and after a resample
        those are the resampled pixels. ``physical_scale`` is stored on the layer in
        both states so the two can be swapped later.
        """
        if not self._path:
            return None

        if not already_confirmed and self._forced_eager_over_budget() and not self._confirm_eager_over_budget():
            return None

        if not already_confirmed and self._lazy_read_over_budget() and not self._confirm_lazy_read_over_budget():
            return None

        self._resample_warning_label.setText("")
        try:
            # The file was described at Browse time and is opened again here, so this is
            # the resource acquisition that has to prove it is the same file. Practical
            # change detection, not proof the bytes are the same: see _core.FileStamp
            # for what it does and does not see.
            check_unchanged(self._path, self._stamp, when="the pixels were read")
            with nd2.ND2File(self._path) as nd2_file:
                axes_src = list(nd2_file.sizes.keys())
                whole_file_bytes = estimate_nbytes(tuple(nd2_file.sizes.values()), self._dtype)
                try:
                    # Guarded per block, the same as the reader's lazy path. nd2 answers
                    # a frame it cannot reach with np.zeros, so a file truncated under a
                    # live layer shows a black image and raises nothing. See
                    # _core.guard_blocks.
                    data_src = guard_blocks(nd2_file.to_dask(**LAZY_KWARGS), self._path, self._stamp)
                except Exception as exc:
                    # Record it, re-resolve, and ask -- do not allocate. asarray() here
                    # reads the whole file, every position and every channel, whatever
                    # is ticked, and it is the one step that cannot be taken back once
                    # the machine is out of memory.
                    self._lazy_failure = str(exc).strip() or type(exc).__name__
                    if not self._confirm_eager_after_lazy_failure(whole_file_bytes):
                        self._notify(
                            "Nothing was loaded. This file cannot be read lazily, and the eager read was declined."
                        )
                        self._update_result_shape_labels()
                        return None
                    # Immediately before the materialisation, because this is the step
                    # that spends the memory and cannot be taken back.
                    check_unchanged(self._path, self._stamp, when="the whole file was read into memory")
                    data_src = np.asarray(nd2_file.asarray())
        except LazyUnavailableError:
            raise
        except SourceChangedError as exc:
            self._notify(str(exc))
            return None
        except Exception as exc:
            # The file can become unreadable between browsing and loading, and a partly
            # written acquisition reads its metadata but not its frames.
            self._notify(_describe_file_error(self._path, exc))
            return None
        self._update_result_shape_labels()
        lazy_mode = self._use_dask_for_load() and isinstance(data_src, da.Array)
        pos_map, array_axes = self._position_channel_arrays_from_data(data_src, axes_src)
        # S is a colour component, not a coordinate: it stays in the array and is handed
        # to napari via rgb=True, but it gets no scale entry, no axis label, no slider.
        is_rgb = self._rgb_ready()
        layer_axes = [ax for ax in array_axes if ax != "S"] if is_rgb else list(array_axes)
        if "S" in array_axes and not is_rgb:
            self._notify(
                f"This file has a sample axis of {self._sizes.get('S', '?')}, which napari cannot show "
                "as colour. It is loaded as an ordinary axis with its own slider."
            )

        selected_channels = self._selected_channels()
        selected_positions = self._selected_positions()
        if not selected_channels or not selected_positions:
            missing = "channel" if not selected_channels else "position"
            self._notify(f"Nothing to load: no {missing} is selected. Tick at least one, or press All.")
            return None

        base_name = Path(self._path).stem
        # Once, over the FULL source channel list, so a subset load names its channels
        # exactly as a whole-file load would.
        labels = channel_labels(list(self._channel_names))
        planned: list[_PlannedLayer] = []
        # Descending, so the layer napari puts on top is (position 0, channel 0) and the
        # list reads in the same order as the checkboxes. See
        # napari_nd2._files.load_order for the mapping.
        wanted = (
            load_order((p, c) for p in selected_positions for c in selected_channels) if pairs is None else list(pairs)
        )

        base_shape = tuple(int(self._sizes[ax]) for ax in array_axes if ax in self._sizes)
        notes = [self._isotropic_skip_reason(list(array_axes))]
        if len(base_shape) == len(array_axes):
            notes.append(self._degenerate_axis_note(list(array_axes), base_shape))
        skip_reason = " ".join(note for note in notes if note)
        if skip_reason and not lazy_mode:
            self._resample_warning_label.setText(skip_reason)
            self._notify(skip_reason)

        interp_order = self._interp_order(self._interp_combo)
        iso_order = manual_order = interp_order

        # Decided once for the whole load, because it is a fact about the file and not
        # about any one layer. Deciding it inside the loop is how half a group ends up
        # in a different coordinate mode from the rest.
        #
        # OFF THE RADIO, which is the same place `_selection_now` reads it and therefore
        # the same answer the difference engine compares against. The radio and
        # `self._settings.use_physical_scale` are deliberately allowed to disagree:
        # `_show_entry` puts a row's remembered units back on the radio with every
        # signal blocked, so that showing a file does not rewrite the viewer's setting.
        # A viewer holding two files can therefore reach radio=pixels with
        # setting=physical, where reading the setting would build a micron layer into a
        # group of pixel layers while the panel reads "Pixels".
        #
        # The setting keeps its own job: it is what a freshly built panel in this viewer
        # starts in, and what survives a dock close.
        use_physical = self._units_physical_radio.isChecked()
        if use_physical:
            uncalibrated = _uncalibrated_axes(self._voxel_um, list(layer_axes))
            if uncalibrated:
                # Every spatial axis or none. A file with no Z calibration loaded in
                # microns gives a scale of (1.0, 0.5, 0.5): Z at one pixel per plane
                # while XY are microns, which is not a partial geometry but a wrong one,
                # and it only becomes visible on a switch to 3D.
                use_physical = False
                self._snap_units_to_pixels(
                    f"Loading '{Path(self._path).name}' in pixels instead: this file has no "
                    f"{'/'.join(uncalibrated)} calibration, and applying microns to the other axes "
                    "would give the layers one axis in pixels and the rest in microns. The layer "
                    "metadata records the uncalibrated axes as unknown rather than guessing a size."
                )
        if use_physical:
            drawn = self._annotation_layers()
            if drawn:
                # The same warning the µm button raises, because the load does the
                # same thing.
                self._notify(
                    f"{len(drawn)} annotation layer(s) are in the viewer and are not transformed "
                    "with ND2 images. Loading in µm may misalign annotations that belong to one."
                )

        for pos_idx, ch_idx in wanted:
            channels = pos_map.get(pos_idx)
            if not channels:
                continue
            if ch_idx >= len(channels):
                continue
            arr = channels[ch_idx]

            if lazy_mode:
                iso_zoom = [1.0] * len(array_axes)
                manual_zoom = [1.0] * len(array_axes)
            else:
                if isinstance(arr, da.Array):
                    try:
                        arr = np.asarray(arr.compute())
                    except Exception as exc:
                        # to_dask() builds the array without touching a frame, so a
                        # per-frame decode failure -- a legacy file with no
                        # imagecodecs is the common one -- arrives here rather than
                        # at open. Uncaught, it leaves napari with a traceback that
                        # never names the file.
                        self._notify(_describe_file_error(self._path, exc))
                        return None

                iso_zoom = self._isotropic_zoom(array_axes, tuple(arr.shape))
                arr, iso_zoom = self._zoom_with_ram_guard(arr, iso_zoom, iso_order, "Isotropic resample")

                manual_zoom = self._manual_zoom(tuple(arr.shape), array_axes)
                arr, manual_zoom = self._zoom_with_ram_guard(arr, manual_zoom, manual_order, "Custom shape")

            effective_zoom = [a * b for a, b in zip(iso_zoom, manual_zoom, strict=True)]
            # physical_scale is a data contract, not a display value: it is where the
            # truth about the file survives the toggle stripping units out of
            # layer.scale. An uncalibrated axis stays None here, per axis, so a script
            # reading it can tell "unknown" from "1 µm".
            physical_scale = tuple(
                _scaled_voxel(self._voxel_um[axis], effective_zoom[array_axes.index(axis)])
                if axis in _SPATIAL_AXES
                else None
                for axis in layer_axes
            )
            # layer.scale cannot hold None, so unknown axes fall back to 1.0 there --
            # and only there. When the toggle is off everything is 1.0 anyway, so
            # labels drawn at scale 1 overlay the pixels 1:1.
            if use_physical:
                # Every axis is calibrated by now, so a None here is T or a sample
                # axis, which have no physical size and belong at 1.
                applied_scale = tuple(1.0 if s is None else float(s) for s in physical_scale)
            else:
                applied_scale = (1.0,) * len(layer_axes)

            name_parts = [base_name]
            if "P" in self._axes:
                pos_name = self._position_names[pos_idx] if pos_idx < len(self._position_names) else f"pos{pos_idx}"
                name_parts.append(pos_name)
            if "C" in self._axes:
                name_parts.append(labels[ch_idx] if ch_idx < len(labels) else f"ch{ch_idx}")

            planned.append(
                _PlannedLayer(
                    data=arr,
                    name="_".join(name_parts),
                    scale=tuple(applied_scale),
                    axis_labels=tuple(layer_axes),
                    rgb=is_rgb,
                    physical_scale=physical_scale,
                    position_index=pos_idx,
                    channel_index=ch_idx,
                )
            )
            self._maybe_note_volume_texture_limit(tuple(arr.shape))

        expected = len(wanted)
        if len(planned) < expected:
            # Both `continue` branches above skip a position or a channel the file
            # turned out not to have, which happens when the file is replaced between
            # Browse and Load. Said out loud, or the load group is named after the file
            # and the summary line counts more layers than there are.
            self._notify(
                f"Only {len(planned)} of the {expected} selected layers could be read from "
                f"'{Path(self._path).name}'. The file may have changed since it was opened. "
                "Browse to it again to see what it holds now."
            )
        return planned, "physical" if use_physical else "pixel"

    def _add_planned_layers(self, planned: list[_PlannedLayer], load_id: str, coordinate_mode: str) -> list | None:
        """Add every prepared layer, or none of them.

        A load is one act. A failure at the twelfth of fifteen layers would otherwise
        leave eleven in the viewer, a load group carrying only part of its own file,
        and a units control acting on the fragment. The whole selection is prepared
        first, so by the time anything is added the only thing left that can fail is
        napari, and if it does the layers already added go back out.

        Returns the added layers, or None when the load was rolled back and reported.
        """
        added: list = []
        # Identity, not equality: napari layers do not compare by value, and a layer
        # inserted by an add_image that then raised never reaches `added`.
        before = {id(layer) for layer in self._all_layers()}
        selection_before = self._remember_selection()
        try:
            for spec in planned:
                layer = self.viewer.add_image(
                    spec.data,
                    name=spec.name,
                    scale=spec.scale,
                    axis_labels=list(spec.axis_labels),
                    rgb=spec.rgb,
                )
                added.append(layer)
                self._stamp_layer(layer, spec, load_id, coordinate_mode)
        except Exception as exc:
            # Anything that arrived while this load was running, whether or not it
            # reached `added`. An add_image that inserts and then raises leaves a layer
            # nothing here recorded, which would otherwise stay behind carrying no load
            # id, invisible to the plugin's own controls.
            orphans = [layer for layer in self._all_layers() if id(layer) not in before]
            removed = self._roll_back(orphans)
            self._restore_selection(selection_before)
            remaining = len(orphans) - removed
            tail = (
                "so the viewer is as it was."
                if not remaining
                else f"{remaining} could not be removed and are still there."
            )
            self._notify(
                f"'{Path(self._path).name}' could not be loaded: {type(exc).__name__}: {exc}. "
                f"{removed} of {len(planned)} layers had been added and were removed again, {tail}"
            )
            _suppressed(f"add layer {len(added)} of {len(planned)}", exc)
            registry.forget(self.viewer, load_id)
            return None
        registry.register(self.viewer, load_id, added, snapshot=self._snapshot())
        return added

    # --- Update -------------------------------------------------------------
    #
    # Update is a difference, not a reload. Layers that stay selected are not rebuilt
    # and not touched, so the contrast limits, colormap, gamma, opacity, blending,
    # visibility, name and list position a user has set on them all survive.

    def _selection_now(self) -> Selection:
        """Every control that decides what a load produces, as one frozen value."""
        if self._memory_lazy_radio.isChecked():
            memory = "lazy"
        elif self._memory_eager_radio.isChecked():
            memory = "eager"
        else:
            memory = "auto"
        if self._resample_iso_radio.isChecked():
            resample = "isotropic"
        elif self._resample_custom_radio.isChecked():
            resample = "custom"
        else:
            resample = "off"
        return Selection(
            positions=tuple(self._selected_positions()),
            channels=tuple(self._selected_channels()),
            memory=memory,
            units="physical" if self._units_physical_radio.isChecked() else "pixel",
            resample=resample,
            targets=(self._target_z_spin.value(), self._target_y_spin.value(), self._target_x_spin.value()),
            interpolation=self._interp_combo.currentText(),
            keep_ratio=self._keep_ratio_checkbox.isChecked(),
        )

    def _entry(self, *, create: bool = False):
        """The file-list row this panel is showing, or None.

        The row the user is looking at, not the newest row for the path. One path can
        have several rows, because opening a file twice really does produce two sets of
        layers, so "which row" is a question the panel answers by which one it is
        showing rather than by the path alone.

        Created on demand for a file the panel has read but nothing has loaded yet,
        because the first Update of such a file is an ordinary load and it still has to
        be recorded as an entry when it lands.
        """
        if not self._path:
            return None
        listing = for_viewer(self.viewer)
        found = listing.current
        if found is None or found.path != self._path:
            found = listing.find(self._path)
        if found is None and create:
            found = listing.add(self._path, self._snapshot(), self._selection_now(), None, viewer=self.viewer)
        return found

    def _wanted_state(self, mode: str | None = None) -> DesiredState:
        """What the panel is asking for, in the terms a recipe records.

        ``mode`` is the RESOLVED strategy, because Auto is a question and this needs
        the answer. It is passed in rather than resolved here: resolving is not free
        and, more to the point, resolving twice in one pass re-enters through a radio's
        own signal and recurses until the stack runs out.
        """
        selection = self._selection_now()
        raw = tuple(int(self._sizes[ax]) for ax in self._array_axes() if ax in self._sizes)
        strategy = mode or self.resolve_strategy().mode
        return DesiredState(
            strategy=strategy,
            resample=normalise_resample(selection, raw or None, strategy=strategy, produced=self._resampled_shape()),
            coordinate_mode=selection.units,
            stamp=self._stamp,
        )

    def _recipe_for(self, spec: _PlannedLayer, coordinate_mode: str, mode: str) -> Recipe:
        """What one prepared layer was actually built from."""
        wanted = self._wanted_state(mode)
        return Recipe(
            position=spec.position_index,
            channel=spec.channel_index,
            strategy=wanted.strategy,
            resample=wanted.resample,
            coordinate_mode=coordinate_mode,
            shape=tuple(int(size) for size in getattr(spec.data, "shape", ()) or ()),
            scale=tuple(float(value) for value in spec.scale),
            stamp=self._stamp,
        )

    def _current_plan(self) -> UpdatePlan:
        """What Update would do right now. Pure, and safe to call from a label.

        Always computed against a throwaway copy of the row carrying whatever is ticked
        at this moment, so that asking what Update would do never writes anything: not
        into the list for a file nothing has loaded, and not into the row's stored
        selection either. That write is Update's to make, and a label that makes it too
        writes the panel's half-reset state into a row that is about to be superseded.
        """
        if not self._path:
            return UpdatePlan(blocked="Nothing to update: open an ND2 file first.")
        shown = self._entry()
        entry = FileEntry(
            path=self._path,
            snapshot=dict(shown.snapshot) if shown is not None else {},
            selection=self._selection_now(),
            load_id=shown.load_id if shown is not None else None,
            # Carried, or the line under the button could never say that an add is a
            # layer somebody deleted: the copy would always claim it had applied
            # nothing. Read only, like everything else about the throwaway row.
            applied_pairs=shown.applied_pairs if shown is not None else frozenset(),
        )
        mode = self.resolve_strategy().mode
        return plan_update(
            entry,
            self.viewer,
            lazy_wanted=mode == "lazy",
            wanted=self._wanted_state(mode),
        )

    #: Fraction of free memory an update's ADDITIONAL allocation may reach before the
    #: panel asks. The same fraction Auto uses to refuse an eager LOAD, because an
    #: update prepares at least as much as a load of the same layers.
    UPDATE_PEAK_FRACTION = 0.5

    def _update_peak_bytes(self, plan: UpdatePlan) -> tuple[int, int, int] | None:
        """The estimate, built from what the layers will be rather than what the file is.

        None when it cannot be worked out at all, which is not the same answer as zero
        bytes. Nothing reaches this with an unusable ``_sizes``, because ``_axes`` is
        the key list of ``_sizes`` and a cleared ``_sizes`` clears the path with it, so
        ``_apply_update`` returns before this on ``entry is None``. It says so anyway,
        because the caller acts on the number and zero means "admit".
        """
        entry = self._entry()
        if entry is None or not self._sizes:
            return None
        prepared = set(plan.add) | set(plan.replace)
        present = entry.loaded_pairs(self.viewer)
        lazy = self._use_dask_for_load()
        # What the prepared layers will actually be, resample and all: the file's own
        # shape describes something about to be interpolated and reads far too low.
        output = None if lazy else self._resampled_shape()
        # What the resident layers really hold, read off them. They were built with
        # whatever was selected at the time, which is not what is selected now, so
        # deriving it from the file would be wrong by exactly that.
        resident = 0
        for layer in present.values():
            if is_lazy(layer):
                continue
            data = getattr(layer, "data", None)
            resident += int(getattr(data, "nbytes", 0) or 0)
        return update_peak(
            self._sizes,
            self._axes,
            self._dtype,
            self._dask_chunk,
            prepared=len(prepared),
            prepared_positions=len({position for position, _ in prepared}),
            resident_bytes=resident,
            lazy_wanted=lazy,
            output_shape=output,
            # Above order 1 scipy allocates a float64 copy of what it filters, whatever
            # the dtype the file holds, and the combo offers it.
            prefilter=not lazy and self._resample_asked() and self._interp_order(self._interp_combo) > 1,
        )

    def _resampled_shape(self) -> tuple[int, ...] | None:
        """The per-layer shape the current settings will actually produce.

        The whole chain, not half of it. ``_preview_output_shape`` stops after the
        isotropic step, so reading it alone counts a custom target at the shape the
        file already has and the figure never moves when a bigger one is asked for.
        """
        iso = self._preview_output_shape()
        if not iso:
            return None
        if self._resample_custom_radio.isChecked():
            return tuple(shape_after_zoom(iso, self._manual_zoom(iso, self._array_axes())))
        return tuple(iso)

    def _added_by_update(self, plan: UpdatePlan) -> int | None:
        """What this update will ALLOCATE on top of what the process already holds.

        The quantity the admission acts on, and it deliberately does not include the
        resident layers. ``psutil.virtual_memory().available`` is ``inactive + free`` on
        this platform, and the pages a process is already holding are not free, so
        adding them back counts the same bytes on both sides of the comparison. The
        sharpest form of that: replacing eager layers with lazy ones FREES memory.

        At the PEAK rather than at rest, which is the conservative one. A layer being
        replaced holds its old array until the new one exists, so what is allocated on
        top is the whole of the new arrays. At rest the same update can be a net
        release, and admitting on that figure would let an update through that cannot
        get to the point of releasing anything.

        A LAZY PREPARE IS A READ, AND A READ IS AN ALLOCATION WHILE IT HAPPENS, here,
        on the main thread, as napari materialises a display slice per position while it
        inserts. What survives it is a bounded cache rather than the layer, so a lazy
        update allocates nothing THAT STAYS, which is a different sentence from
        allocating nothing: on a ten-position file a lazy update of 39 layers reaches
        gigabytes at its peak. The lazy figure therefore goes through, and it is one
        ``update_peak`` already computes through ``lazy_costs``.

        None when the figures cannot be worked out, which the caller must not read as
        zero.
        """
        figures = self._update_peak_bytes(plan)
        if figures is None:
            return None
        prepare, _resident, _peak = figures
        return prepare

    def _confirm_update_peak(self, plan: UpdatePlan) -> bool:
        """Ask before an update whose estimate does not comfortably fit.

        The same shape and the same default to Cancel as the eager-load confirmation,
        because it is the same decision: memory is about to be spent that nobody asked
        to spend. It differs in the figure, which is a PEAK rather than a total, because
        prepare-first means the new arrays and the old ones exist together.

        Asked on what the update ALLOCATES, and the total peak is information inside the
        sentence rather than the thing compared. See ``_added_by_update`` for why the
        resident layers are not in the sum.

        An update that cannot be sized, and an update that can be sized against free
        memory that cannot be read, both ask rather than passing in silence. An update
        that allocates nothing is exempt and goes ahead, and that means an update which
        PREPARES nothing: a pure remove, or a press with no work in it. A lazy update is
        not in that class, whatever it holds afterwards, because inserting it reads.

        Headless, it refuses rather than answering on the caller's behalf. Five of the
        six modals on this panel take that shape and the sixth,
        `_confirm_eager_after_lazy_failure`, RAISES instead, because there is no safe
        default answer to "read the whole file anyway".
        """
        added = self._added_by_update(plan)
        free = available_ram_bytes()
        if added == 0:
            return True
        if added is not None and free is not None and added <= self.UPDATE_PEAK_FRACTION * free:
            return True
        if added is None:
            detail = (
                "This update's size cannot be worked out from what is known about this file, so "
                "there is no saying whether it fits in memory."
            )
        elif free is None:
            detail = (
                f"This update's estimated additional peak is {self._format_bytes(added)} on top of "
                "what is already loaded, and free memory could not be read, so there is no saying "
                "whether it fits."
            )
        else:
            _prepare, resident, peak = self._update_peak_bytes(plan)
            detail = (
                f"This update's estimated additional peak is {self._format_bytes(added)} on top of "
                f"what is already loaded, and {self._format_bytes(free)} is free. While it runs the "
                f"process holds an estimated {self._format_bytes(peak)}, because the new layers are "
                f"prepared beside the {self._format_bytes(resident)} of pixels the layers already "
                "there hold in memory, before any of it is let go.\n\nThose figures are computed "
                "from the shapes rather than measured, and the real peak can fall either side of "
                "them."
            )
        if self._no_one_to_ask():
            self._notify(f"Nothing was updated. {detail}")
            return False
        answer = QMessageBox.warning(
            self,
            "This update may not fit in memory",
            f"{detail}\n\nGo ahead anyway?",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _update_peak_line(self, plan: UpdatePlan) -> str:
        """What the update holds at once, which is not what a load holds.

        Prepare-first means the new arrays and the old ones exist together, so the
        figure is their sum. Saying only what the new ones cost understates an eager
        reload of a group by exactly the size of the group.

        An ESTIMATE, and it says so, because it is not a bound in either direction: the
        arithmetic reads a little under the real peak on most presses and well over it
        on a Cubic downsample, and "holds at least" would be false for the second kind.
        """
        entry = self._entry()
        if entry is None or plan.blocked or not plan:
            return ""
        figures = self._update_peak_bytes(plan)
        if figures is None:
            return " Its size cannot be worked out from what is known about this file."
        prepare, resident, peak = figures
        if not peak:
            return ""
        return (
            f" Estimated additional peak {self._format_bytes(prepare)} while it runs, beside "
            f"{self._format_bytes(resident)} of pixels already in memory, for an estimated "
            f"{self._format_bytes(peak)} at once. Computed from the shapes, not measured."
        )

    def _refresh_update_button(self) -> None:
        """The preview under the button, and whether the button can be pressed.

        Disabled with the reason on screen rather than disabled in silence. A control
        that cannot be pressed and does not say why reads as broken.
        """
        if self._update_button is None or self._batching:
            return
        plan = self._current_plan()
        self._update_button.setEnabled(not plan.blocked and bool(plan))
        self._update_preview_label.setText(plan.summary() + self._update_peak_line(plan))

    def _update_into_napari(self) -> None:
        """Slot boundary for Update. Nothing may escape from here.

        The same contract as Load: an exception leaving a Qt slot unwinds through Qt,
        which inside napari is a traceback naming no file and outside it is SIGABRT.
        LazyUnavailableError is let through, because it is raised only where there is
        no dialog to ask on.
        """
        try:
            self._apply_update()
        except LazyUnavailableError:
            raise
        except Exception as exc:
            self._notify(_describe_file_error(self._path, exc))
            _suppressed(f"update '{Path(self._path).name}'", exc)
        finally:
            # Whatever happened, including nothing. Every early return of
            # `_apply_update` leaves a preview describing a difference that has since
            # been applied, refused or superseded.
            self._refresh_update_button()

    def _apply_update(self) -> None:
        """Prepare everything, then add, then swap in place, then remove."""
        entry = self._entry(create=True)
        if entry is None:
            self._notify("Nothing to update: open an ND2 file first.")
            return
        entry.selection = self._selection_now()
        mode = self.resolve_strategy().mode
        plan = plan_update(
            entry,
            self.viewer,
            lazy_wanted=mode == "lazy",
            wanted=self._wanted_state(mode),
        )
        if plan.blocked:
            self._notify(plan.blocked)
            return

        present = entry.loaded_pairs(self.viewer)
        taken = list(plan.conflict)
        # Someone ran layer.data = processed in the console, and that array is theirs
        # from that moment. Name, order and display settings are still the panel's to
        # change; what is refused is only the overwrite.
        names = ", ".join(sorted(f"'{present[pair].name}'" for pair in taken if pair in present))
        one = len(taken) == 1
        if plan.held_back:
            # A strategy, resample or units change is a change to the whole group. One
            # layer of it cannot be touched, so the rest are left where they are rather
            # than ending up on a different footing from it. Adds and removes are
            # independent and still go through.
            count = len(plan.held_back)
            self._notify(
                f"{names} {'holds' if one else 'hold'} data this plugin did not put there. Reloading or "
                f"rescaling is done to the whole file at once, so the other {count} "
                f"layer{'' if count == 1 else 's'} this update would have changed or added "
                f"{'was' if count == 1 else 'were'} left alone too, rather than ending up on a different "
                f"footing from it. Delete {'that layer' if one else 'those layers'} from the layer list "
                "and press Update again. Unticking the channel does not do it, because this plugin "
                "does not throw away an array that has taken the place of one it loaded."
            )
        elif taken and not plan:
            self._notify(
                f"{names} {'holds' if one else 'hold'} data this plugin did not put there, so "
                f"{'it was' if one else 'they were'} left exactly as {'it is' if one else 'they are'} "
                "and nothing else was asked for. Delete "
                f"{'that layer' if one else 'those layers'} from the layer list to be rid of "
                f"{'it' if one else 'them'}: unticking a channel does not, because throwing an array "
                "away is worse than writing over it."
            )
            return
        # Held, not said. The memory gate, the file read and the commit are all still
        # in front of this, so a sentence emitted here would claim everything else was
        # done before any of it was. What it says about the taken-over layers is true
        # whatever happens next, and only the last clause depends on the outcome.
        left_alone = ""
        if taken and plan and not plan.held_back:
            # The conflict branch an untick lands in when the same press has other work
            # to do, so it has to name the way out: deleting the layer.
            refused = [pair for pair in plan.refused_removal if pair in present]
            escape = ""
            if refused:
                these = ", ".join(sorted(f"'{present[pair].name}'" for pair in refused))
                only = len(refused) == 1
                escape = (
                    f" Unticking did not take {these} away, because throwing an array away is worse than "
                    f"writing over it. Delete {'that layer' if only else 'those layers'} from the layer "
                    f"list to be rid of {'it' if only else 'them'}."
                )
            left_alone = (
                f"{names} {'holds' if one else 'hold'} data this plugin did not put there and "
                f"{'was' if one else 'were'} left exactly as {'it is' if one else 'they are'}, neither "
                f"written over nor removed.{escape}"
            )

        def say_what_became_of_the_rest(applied: bool) -> None:
            """The last clause, once the press has an outcome to describe.

            Said exactly once, and every path that leaves `_apply_update` goes through
            here. Holding the sentence for an outcome is a way to lose it altogether:
            an exception between the build and any of the four exits would drop it, and
            a file that cannot be read lazily raises out of the slot on purpose.
            """
            nonlocal said_already
            if not left_alone or said_already:
                return
            said_already = True
            self._notify(
                f"{left_alone} Everything else this update asked for was done."
                if applied
                else f"{left_alone} Nothing else was changed either."
            )

        said_already = False

        if not plan:
            if not taken and not plan.held_back:
                self._notify("Nothing to update: the viewer already matches this selection.")
            return

        # The whole of the work, so that anything raising out of it still finishes the
        # sentence before it goes: `_update_into_napari` lets LazyUnavailableError
        # through on purpose.
        try:
            # Asked before anything is read, and asked here rather than inside
            # _prepare_selection, which already raises the forced-eager dialog quoting
            # the LOAD figure for the whole selection. Two dialogs about the same
            # press, quoting two different numbers, is worse than one.
            if not self._confirm_update_peak(plan):
                say_what_became_of_the_rest(False)
                return

            # Bumped before the reading starts. A slow update that finishes after a
            # newer one has begun must not write, and this is how it finds out.
            entry.generation += 1
            generation = entry.generation

            pairs = tuple(load_order(set(plan.add) | set(plan.replace)))
            if pairs:
                prepared = self._prepare_selection(pairs=pairs, already_confirmed=True)
                if prepared is None:
                    say_what_became_of_the_rest(False)
                    return
                planned, coordinate_mode = prepared
            else:
                # The radio, for the same reason `_prepare_selection` reads it: this is
                # the pure-transform press, and it has to decide the mode from the
                # control the plan was computed off.
                planned, coordinate_mode = [], "physical" if self._units_physical_radio.isChecked() else "pixel"

            if entry.generation != generation:
                self._stale_update(entry, generation)
                return
            outcome = self._commit_update(entry, plan, planned, coordinate_mode, present, generation)
            if outcome is not None:
                # None is the stale case, which says nothing on purpose: a newer press
                # is the one that counts and this one has no outcome to describe.
                say_what_became_of_the_rest(outcome)
        except BaseException:
            # Said, then re-raised unchanged, so the slot boundary above still reports
            # it and `LazyUnavailableError` still reaches the caller it is documented
            # for.
            say_what_became_of_the_rest(False)
            raise

    def _stale_update(self, entry, generation: int) -> None:
        """Say nothing and write nothing. A newer Update is the one that counts."""
        _suppressed(
            f"write generation {generation} of '{Path(self._path).name}'",
            RuntimeError(f"generation {entry.generation} started while it was reading"),
            expected=True,
        )

    def _commit_update(
        self,
        entry,
        plan: UpdatePlan,
        planned: list,
        coordinate_mode: str,
        present: dict,
        generation: int,
    ) -> bool | None:
        """The three phases, in the one order that can be taken back.

        Add first, then swap, then remove. Removal is last because it is the one step
        that cannot be undone by putting something back: a removed layer's place in the
        list and its display settings are gone. Everything before it rolls back, so a
        failure while adding or swapping leaves the viewer as it was.

        Returns True where the apply went through IN FULL, False where it was rolled
        back or covered less than the plan named, and None where a newer press overtook
        this one. The caller has a sentence to finish that depends on which it was, and
        a read that comes back short adds nothing, so it is not a True.
        """
        load_id = entry.load_id or new_load_id()
        by_pair = {(spec.position_index, spec.channel_index): spec for spec in planned}
        added: list = []
        swapped: list[tuple] = []
        vanished: list = []
        # Pairs the plan named that this press could not act on, because the read came
        # back without them. A press that did less than the plan asked has not "gone
        # through".
        short: list = []
        # Held back until the whole apply has succeeded. A recipe written for a layer
        # whose update was then rolled back would describe something that is not there,
        # and the next difference would be computed against it.
        recipes: list[tuple] = []
        selection_before = self._remember_selection()
        # One update is one act, so the two listeners that walk the whole layer list run
        # once at the end rather than once per layer: on an eight to eighty layer
        # update that is 22 percent of the whole press.
        self._batching = True
        try:
            for pair in load_order(plan.add):
                spec = by_pair.get(pair)
                if spec is None:
                    # The read came back without this pair. `_prepare_selection` has
                    # already said so, and the press is doing less than the plan asked,
                    # which is what `short` carries to the caller.
                    short.append(pair)
                    continue
                layer = self._insert_layer(entry, spec, load_id, coordinate_mode)
                added.append(layer)
                recipes.append((layer, self._recipe_for(spec, coordinate_mode, _strategy_of(layer))))
            if entry.generation != generation:
                raise _StaleUpdate(generation)
            still_here = self._all_layers()
            for pair in plan.replace:
                spec = by_pair.get(pair)
                layer = present.get(pair)
                if spec is None or layer is None:
                    short.append(pair)
                    continue
                if not any(layer is candidate for candidate in still_here):
                    # Deleted while the file was being read. Writing new data into it
                    # would put pixels somewhere nobody can see and leave the panel
                    # describing a layer that is gone.
                    vanished.append(pair)
                    continue
                swapped.append((layer, layer.data))
                # The layer object stays. Only what it holds changes, so every display
                # property set on it survives.
                layer.data = spec.data
                layer.scale = spec.scale
                registry.note_data(self.viewer, layer, spec.data)
                self._stamp_layer(layer, spec, load_id, coordinate_mode)
                recipes.append((layer, self._recipe_for(spec, coordinate_mode, _strategy_of(layer))))
        except Exception as exc:
            self._batching = False
            for layer, previous in reversed(swapped):
                with contextlib.suppress(Exception):
                    layer.data = previous
                    registry.note_data(self.viewer, layer, previous)
            removed = self._roll_back(added)
            self._restore_selection(selection_before)
            if isinstance(exc, _StaleUpdate):
                self._stale_update(entry, generation)
                return None
            self._notify(
                f"'{Path(self._path).name}' could not be updated: {type(exc).__name__}: {exc}. "
                f"{removed} of {len(added)} new layers were taken back and {len(swapped)} were put back, "
                "so the viewer is as it was."
            )
            _suppressed(f"update '{Path(self._path).name}'", exc)
            self._refresh_annotation_warning()
            self._update_layer_state_label()
            return False

        #: Pairs THIS press took out of the viewer, which is the only thing allowed to
        #: take a pair out of `entry.applied_pairs`. Declared before the `try` so the
        #: `finally` can read it whatever happened inside.
        dropped: set[tuple[int, int]] = set()
        # THE WHOLE TAIL, IN A `try`. `layer.scale = ...` in the transform branch below
        # raises IndexError over an array somebody resized in napari's console, which
        # `data_replaced` cannot see, so such a layer is not a conflict and the branch
        # reaches it. Without the `finally`, that raise skips `self._batching = False`,
        # and `_refresh_update_button` returns immediately while that is True, so the
        # preview and the Update button stop answering the tick boxes for the life of
        # the dock.
        try:
            # Nothing failed, so what was applied is now on record.
            for layer, recipe in recipes:
                registry.note_recipe(self.viewer, layer, recipe)
            entry.load_id = load_id
            if vanished:
                # Said rather than absorbed. An update that quietly covered fewer layers
                # than the line under the button promised is the same defect as a memory
                # figure that understates what it reads.
                self._notify(
                    f"{len(vanished)} of the layers this update was going to reload were deleted while it was "
                    "reading, so they were not reloaded. Press Update again to load them."
                )
            gone = 0
            kept_back: list[str] = []
            for pair in sorted(plan.remove, reverse=True):
                layer = present.get(pair)
                if layer is None:
                    continue
                if registry.data_replaced(self.viewer, layer):
                    # Unticking a channel is not permission to delete an array this
                    # plugin did not put there. Overwriting one is refused three lines
                    # up, and throwing it away is worse than overwriting it. The layer
                    # stays, and the sentence says whose it is.
                    kept_back.append(str(getattr(layer, "name", "?")))
                    continue
                try:
                    self.viewer.layers.remove(layer)
                    gone += 1
                    # Recorded per successful removal rather than from `plan.remove`,
                    # because a removal that raises is not one.
                    dropped.add(pair)
                except Exception as exc:
                    _suppressed(f"remove '{getattr(layer, 'name', '?')}' while updating", exc)
            # What the group IS, read off the layers, whatever radio decided it and
            # whatever the press set out to do. Writing it only under Auto leaves an
            # explicit Lazy load carrying a previous Auto answer, and writing the mode
            # the press ASKED for records lazy over layers that preparation fell back to
            # reading eagerly, which the difference then keeps for ever.
            #
            # Not the layers somebody has taken over: `layer.data = np.full(...)` in the
            # console puts a numpy array on a lazy group, which would read back as an
            # eager answer this plugin never gave.
            #
            # IMMEDIATELY AFTER THE REMOVAL LOOP, and both halves of that matter. Above
            # the loop, the list still holds the layers this press is about to delete,
            # so a press that unticks an eager channel and switches Memory to Lazy
            # leaves an entirely lazy group remembering "eager". Below the notifications
            # that follow the loop, an exception in any of them skips the write and puts
            # that same stale answer back.
            #
            # `all()` over an empty list is True, so the empty case is spelled out
            # rather than left to fall through to "lazy": a group with nothing left in
            # it has no answer to remember. A takeover arriving between the plan and the
            # commit reaches that case too, which is the window the loop above
            # re-checks `data_replaced` for.
            here = [layer for layer in entry.layers(self.viewer) if not registry.data_replaced(self.viewer, layer)]
            entry.resolved_memory = ("lazy" if all(is_lazy(layer) for layer in here) else "eager") if here else ""

            if kept_back:
                names = ", ".join(sorted(f"'{name}'" for name in kept_back))
                one = len(kept_back) == 1
                self._notify(
                    f"{names} {'holds' if one else 'hold'} data this plugin did not put there, so "
                    f"{'it was' if one else 'they were'} left in the viewer rather than removed. Delete "
                    f"{'it' if one else 'them'} from the layer list if that is what you want."
                )
            if gone + len(kept_back) < len(plan.remove):
                missed = len(plan.remove) - gone - len(kept_back)
                self._notify(
                    f"{missed} of the {len(plan.remove)} layers to remove could not be removed. "
                    "Everything else this update asked for was done."
                )

            if plan.transform:
                # The pixels are right and only the geometry moves, so this reads no
                # file and rebuilds nothing. The whole group or none of it: a file
                # loaded as fifteen layers is one overlay, and half of it in microns
                # beside half in pixels is a broken picture rather than a choice anyone
                # made.
                physical = coordinate_mode == "physical"
                # Never a layer somebody has taken over. The plan holds a group-wide
                # change back when it can see one, and it cannot see one that arrived
                # while the file was being read, so this is the same refusal at the
                # moment it is acted on.
                moved = [layer for layer in entry.layers(self.viewer) if not registry.data_replaced(self.viewer, layer)]
                # The same question the µm button asks. `_uncalibrated_in_group` asks
                # about SPATIAL axes only: T has no physical size on any file, so a
                # check over the whole stored scale calls every timelapse uncalibrated.
                uncalibrated = self._uncalibrated_in_group(moved) if physical else []
                # PREFLIGHT, over every layer of the group and in both directions,
                # before any of them is moved. A layer whose array no longer has the
                # layer's own number of dimensions raises IndexError out of napari's
                # slicer on ANY scale assignment, and a layer whose stored scale is not
                # its own length has nothing to apply; a loop that finds either out on
                # its fourth layer has already moved three.
                blocked = self._untransformable_in_group(moved)
                # What this press DID, built once because both refusals below end in it:
                # the preflight's, and the one for a failure that arrives after the
                # preflight has already said yes.
                did = []
                if added:
                    did.append(f"{len(added)} layer{'' if len(added) == 1 else 's'} added")
                if swapped:
                    did.append(f"{len(swapped)} reloaded")
                if gone:
                    did.append(f"{gone} removed")
                rest = f" The rest of the press went through: {_joined(did)}." if did else " Nothing was changed."
                if uncalibrated or blocked:
                    # Refused whole, said out loud, and the radio goes back to what was
                    # really applied, because a lit µm radio over pixel layers is the
                    # panel describing layers that do not exist. No recipe is written,
                    # so the next press still offers the change rather than believing it
                    # was made.
                    #
                    # The last clause says what THIS press did, and the press has
                    # already added, swapped and removed by now, so the button's tail
                    # of "Nothing was changed" would be false here.
                    #
                    # The plan named these pairs and this press did not act on them, so
                    # it did less than it was asked, the same as a short read.
                    short.extend(plan.transform)
                    name = _group_source_name(moved)
                    why = (
                        self._uncalibrated_refusal(name, uncalibrated)
                        if uncalibrated
                        else self._untransformable_refusal(name, physical, blocked)
                    )
                    # Back to what the group is actually in, which for a refused switch
                    # is the direction the press did NOT ask for: the array check above
                    # is not conditional on which way the press was going, and a group
                    # in microns whose switch to pixels is refused must be left showing
                    # microns.
                    self._snap_units_to(not physical, f"{why} The coordinate mode was left as it was.{rest}")
                else:
                    try:
                        self._apply_coordinate_mode(moved, physical=physical, recipes=True)
                    except _CoordinateChangeFailed as failure:
                        # Every layer is back where it was by the time this is caught,
                        # so this refusal ends the same way the preflight's does.
                        # Caught HERE rather than let out: the slot boundary above
                        # phrases whatever reaches it as "could not be read as an ND2
                        # file", and this press read no file.
                        short.extend(plan.transform)
                        self._snap_units_to(
                            not physical,
                            f"{failure.sentence(_group_source_name(moved))}"
                            f" The coordinate mode was left as it was.{rest}",
                        )
                        _suppressed(f"set this group to {failure.mode_name}", failure.cause)
                    else:
                        self._sync_layer_units(moved, physical)

        finally:
            # What this plugin has built for this row and has not itself taken away, so
            # the next difference can tell a pair the user has newly ticked from one
            # this plugin built and somebody deleted.
            #
            # ACCUMULATED, NEVER RECOMPUTED. Setting it to whatever is in the viewer
            # drops a pair somebody deleted by hand out of the set, and from then on
            # the panel counts the missing layer as an ordinary new tick.
            #
            # IN THE `finally`, which is the other half of the same rule. The removal
            # loop runs BEFORE the transform branch, so a press that removed pairs and
            # then raised has filled `dropped` and would never reach a write sitting
            # after it; accumulation would then keep the pairs the press itself
            # removed, and re-ticking them would be announced as somebody else's
            # deletion. Here it is right on every path out of the press.
            entry.applied_pairs = (
                frozenset(entry.applied_pairs) | frozenset(entry.loaded_pairs(self.viewer))
            ) - dropped
            self._check_group_bijection(entry, "updating")
            # Every layer of this update is in place, so the listeners that were held
            # back run now, once, with the answer that is worth having. In a `finally`,
            # so a press that raised in the tail above still leaves the panel able to
            # answer.
            self._batching = False
            self._refresh_annotation_warning()
            self._update_layer_state_label()
            # The whole panel, not only the button. The strategy line is one of the
            # things this press can have changed the answer to, and a line describing
            # the state before the press is the same defect as a stale preview.
            self._update_result_shape_labels()
            self._rebuild_file_rows()
        # False where the press covered less than the plan named, whether the read came
        # back short or a layer was deleted while it ran. Both already say so
        # themselves, and this is what stops a second sentence claiming the opposite.
        return not (short or vanished)

    def _check_group_bijection(self, entry, what: str) -> None:
        """After a mutation, say whether the group still describes itself.

        Three things, all of them about ONE group, because a path opened twice really
        does have two groups and each may hold the same pair:

        * every live owned layer of this group answers to exactly one pair;
        * no pair is held by two of them;
        * every one of them has a recipe, which is what the difference compares against
          and what the whole group is blocked for when it is missing.

        Said out loud rather than asserted, so a duplicate becomes a sentence on the
        panel rather than a layer nobody can explain; a check that only raises in a test
        run is a check that was not there when it was needed. It never fails a press:
        the press has already happened by the time this runs, and a wrong sentence about
        a good press is cheaper than an exception thrown over one.

        THE WHOLE BODY IS INSIDE THE GUARD, gathering and sentence alike. A guard around
        the gathering half alone leaves the notification and the two
        `Path(self._path).name` reads that build its text in the open, so a check that
        cannot fail a press could fail one, in a region where an exception is permanent.
        """
        try:
            layers = entry.layers(self.viewer)
            pairs: dict[tuple[int, int], list[str]] = {}
            unpaired: list[str] = []
            recipeless: list[str] = []
            for layer in layers:
                record = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
                name = str(getattr(layer, "name", "?"))
                try:
                    pair = (int(record["position_index"]), int(record["channel_index"]))
                except (KeyError, TypeError, ValueError):
                    unpaired.append(name)
                    continue
                pairs.setdefault(pair, []).append(name)
                if registry.recipe_of(self.viewer, layer) is None:
                    recipeless.append(name)
            twice = {pair: names for pair, names in pairs.items() if len(names) > 1}
            if not (twice or unpaired or recipeless):
                return
            troubles = []
            if twice:
                troubles.append(
                    _joined(
                        f"position {pair[0]}, channel {pair[1]} is held by {len(names)} layers "
                        f"({_joined(sorted(repr(name) for name in names))})"
                        for pair, names in sorted(twice.items())
                    )
                )
            if unpaired:
                troubles.append(f"{len(unpaired)} layer(s) carry no position and channel: {_joined(sorted(unpaired))}")
            if recipeless:
                troubles.append(f"{len(recipeless)} layer(s) have no record of how they were built")
            name = Path(self._path).name
            self._notify(
                f"After {what} '{name}', this plugin's own bookkeeping does not describe its layers: "
                f"{_joined(troubles)}. The layers themselves are unharmed. This is a defect in the "
                "plugin; please report the sequence of presses that reached it."
            )
            _suppressed(
                f"keep one layer per position and channel while {what} '{name}'",
                RuntimeError("; ".join(troubles)),
            )
        except Exception as exc:
            _suppressed(f"check this file's layers after {what}", exc)

    def _insert_layer(self, entry, spec: _PlannedLayer, load_id: str, coordinate_mode: str):
        """Add one layer and put it where it belongs among its own group.

        napari appends, so a channel added back to a group would land at the end of the
        whole layer list. It is moved to the index its own group says it belongs at, and
        adopted straight away so that the next one placed in the same Update can sit
        beside it.

        The bijection is asked again HERE, immediately before the insert, and not only
        at plan time. Between the plan and this line the panel has raised a
        confirmation, read a file and possibly waited seconds, and a duplicate has to be
        impossible by construction rather than unlikely.
        """
        pair = (spec.position_index, spec.channel_index)
        standing = entry.loaded_pairs(self.viewer).get(pair)
        if standing is not None:
            raise _PairAlreadyLoaded(pair, str(getattr(standing, "name", "?")))
        layer = self.viewer.add_image(
            spec.data,
            name=spec.name,
            scale=spec.scale,
            axis_labels=list(spec.axis_labels),
            rgb=spec.rgb,
        )
        self._stamp_layer(layer, spec, load_id, coordinate_mode)
        index = insertion_index(self.viewer, entry, (spec.position_index, spec.channel_index))
        if index is not None:
            with contextlib.suppress(Exception):
                last = len(self.viewer.layers) - 1
                if index != last:
                    self.viewer.layers.move(last, index)
        registry.adopt(self.viewer, load_id, [layer], snapshot=self._snapshot())
        return layer

    def _stamp_layer(self, layer, spec: _PlannedLayer, load_id: str, coordinate_mode: str) -> None:
        """Write the per-layer record. Shared by Load and by Update.

        Always keeps the physical voxel scale on the layer, even while it is displayed
        in pixel coordinates, so it can be re-applied later.

        Description, never a credential. Ownership is decided by identity in the
        registry, because napari copies this dict verbatim into a duplicated or split
        layer.
        """
        layer_metadata = dict(getattr(layer, "metadata", {}) or {})
        layer_metadata["physical_scale"] = spec.physical_scale
        layer_metadata[METADATA_KEY] = LayerRecord(
            load_id=load_id,
            source_path=self._path,
            position_index=spec.position_index,
            channel_index=spec.channel_index,
            coordinate_mode=coordinate_mode,
            channel_name=(
                str(self._channel_names[spec.channel_index]) if spec.channel_index < len(self._channel_names) else ""
            ),
        ).as_dict()
        layer.metadata = layer_metadata

    def _snapshot(self) -> dict:
        """What the file said, kept so the widget can be refilled without reopening it."""
        return {
            "stamp": self._stamp,
            "path": self._path,
            "sizes": dict(self._sizes),
            "axes": list(self._axes),
            "voxel_um": dict(self._voxel_um),
            "channel_names": list(self._channel_names),
            "position_names": list(self._position_names),
            "dtype": str(np.dtype(self._dtype)),
            "is_rgb": bool(self._file_is_rgb),
            "dask_chunk": self._dask_chunk,
        }

    def _remember_selection(self) -> tuple[list, object]:
        """The selection and active layer, to put back if the load is rolled back."""
        try:
            selection = self.viewer.layers.selection
            return list(selection), selection.active
        except (AttributeError, TypeError) as exc:
            _suppressed("read the selection before loading", exc)
            return [], None

    def _restore_selection(self, remembered: tuple[list, object]) -> None:
        """Put back what was selected before a load that has been undone.

        napari selects every layer it adds, so a load that is taken back leaves the
        selection pointing at nothing while the user's own selection is gone. The units
        control resolves its group from the selection, so leaving it cleared silently
        retargets those buttons at a different file.
        """
        previous, active = remembered
        try:
            selection = self.viewer.layers.selection
            present = [layer for layer in previous if layer in self._all_layers()]
            selection.clear()
            for layer in present:
                selection.add(layer)
            selection.active = active if active in present else (present[-1] if present else None)
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            _suppressed("restore the selection after rolling back a load", exc)

    def _roll_back(self, added: list) -> int:
        """Take back the layers this load added, and say how many went.

        Newest first, because removing from the end does not renumber what is still to
        be removed. Every failure is caught, not a chosen few: a removal that raises
        something unexpected would otherwise turn a partial load into a partial
        rollback, which is the outcome this exists to prevent, and the caller needs a
        true count either way.
        """
        removed = 0
        for layer in reversed(added):
            try:
                self.viewer.layers.remove(layer)
                removed += 1
            except Exception as exc:
                name = getattr(layer, "name", "?")
                _suppressed(f"remove '{name}' while rolling back a failed load", exc)
        return removed

    def _after_load(self, added: list) -> None:
        """Refresh the state line. The viewer's own layout is the user's business.

        The selection is deliberately left as napari made it: adding a layer selects it
        and makes it active, so after a Load the newest layer is the active one and
        napari's own layer controls describe it. Widening it would leave
        ``selection.active`` at None, which is what napari does for an ambiguous
        multi-layer selection, and both the layer controls and the 2D/3D hook read
        ``active``. The units control does not need it widened, because it resolves a
        whole load group from any one layer.

        Grid mode is not touched. A stride computed from the layers one Load added is
        only right while those are the only layers there: napari indexes the whole list
        from zero, so anything already in the viewer shifts every tile, deleting one
        shifts them again, and a second file tiles by the first file's channel count.
        """
        if not added:
            return
        self._update_layer_state_label()
        self._rebuild_file_rows()
        # The preview under Update describes a difference against the group this load
        # has just replaced on the panel, so it is wrong from the moment these layers
        # land until something else refreshes it. Through the shape labels, because the
        # strategy line above it can have moved too.
        self._update_result_shape_labels()

    def _maybe_note_volume_texture_limit(self, shape: tuple[int, ...]) -> None:
        """Mention, once, that a large volume will render at reduced detail.

        Informational only, and silent when the limit is unknown. napari already warns
        that it downsampled the texture; this adds the part it leaves out, which is
        that the array is untouched and there is a control for making a smaller one.
        """
        if self._volume_note_shown or len(shape) < 3:
            return
        limit = max_3d_texture_size()
        if limit is None or max(shape[-3:]) <= limit:
            return

        self._volume_note_shown = True
        self._notify(
            f"This volume is {shape[-3:]}, larger than the GPU's 3D texture limit "
            f"of {limit}. napari will render it at reduced detail in 3D view; the "
            "loaded data is unchanged. Use Resample on load -> Custom shape if you want "
            "a smaller array."
        )


ND2DockWidget = ND2ReaderWidget
