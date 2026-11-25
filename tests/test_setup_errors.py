"""Setup steps that fail must say so, rather than being skipped in silence.

The widget connects to the viewer's layer selection while it is being built. A
bare ``except Exception`` around that connect turns a viewer with no connectable
signal into a widget whose state line never refreshes, with nothing anywhere
recording it.

So the connect is pinned twice: that it happens against a viewer that supports
it, and that a viewer which does not gets a log record rather than silence.
"""

from __future__ import annotations

import gc
import types
import logging

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer


def test_the_selection_listener_is_actually_connected(qtbot) -> None:
    """The listener has to be live, not merely attempted."""
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)

    assert widget._selection_events is not None, "the connect was skipped"
    assert widget._update_layer_state_label in viewer.layers.selection.events._cbs


def test_the_listener_is_connected_to_a_real_napari_viewer_too(qtbot, monkeypatch) -> None:
    """`_cbs` exists only on the stand-in, so the check above pins the stand-in.

    This one pins napari: connect against a real ViewerModel and prove the
    widget's callback runs when the selection actually changes.
    """
    from napari.components import ViewerModel

    # The spy goes on the class BEFORE construction, so what fires is the
    # widget's own callback rather than a lambda this test connected itself.
    # Connecting our own would pin napari's event group and stay green with the
    # widget's connect deleted, which is the opposite of the point.
    calls: list[int] = []
    monkeypatch.setattr(
        ND2ReaderWidget, "_update_layer_state_label", lambda self, *a, **k: calls.append(1), raising=True
    )

    viewer = ViewerModel()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    assert widget._selection_events is not None

    calls.clear()
    viewer.add_image(np.zeros((4, 4), np.uint16))

    assert calls, "the widget's own callback never fired on a real viewer"


def test_a_viewer_without_a_connectable_selection_is_logged_not_swallowed(qtbot, caplog) -> None:
    """A viewer whose selection carries no ``connect`` must leave a record."""

    class _NoEvents(FakeViewer):
        def __init__(self):
            super().__init__()
            # An object with no connect at all.
            self.layers.selection.events = types.SimpleNamespace(changed=None)

    with caplog.at_level(logging.WARNING, logger="napari_nd2_loader"):
        widget = ND2ReaderWidget(_NoEvents())
        qtbot.addWidget(widget)

    assert widget._selection_events is None
    assert any("layer selection" in record.getMessage() for record in caplog.records), caplog.records


def test_an_unexpected_failure_in_the_connect_is_not_caught_at_all(qtbot) -> None:
    """Narrowed on purpose: only AttributeError and TypeError are a viewer's business.

    Anything else means the code and the library have stopped agreeing, and that
    is worth a traceback rather than a widget that quietly does less.
    """

    class _Exploding(FakeViewer):
        def __init__(self):
            super().__init__()
            events = self.layers.selection.events

            def _boom(_cb):
                raise RuntimeError("psygnal said no")

            events.connect = _boom

    with pytest.raises(RuntimeError, match="psygnal said no"):
        ND2ReaderWidget(_Exploding())


def test_a_metadata_fallback_is_recorded_at_debug(qtbot, caplog, monkeypatch) -> None:
    """The per-file fallbacks are expected on odd files, so they log at debug.

    They are still recorded: a file whose voxel_size raises otherwise produces
    three Nones and no trace of why.
    """
    from napari_nd2_loader._widget import _safe_voxel_sizes_um

    class _Raises:
        def voxel_size(self):
            raise OSError("truncated")

    with caplog.at_level(logging.DEBUG, logger="napari_nd2_loader"):
        assert _safe_voxel_sizes_um(_Raises()) == {"Z": None, "Y": None, "X": None}

    assert any("voxel size" in record.getMessage() for record in caplog.records), caplog.records


def test_reading_a_viewer_that_refuses_its_layer_list_is_logged(qtbot, caplog) -> None:
    """`_plugin_layers` guards a read that should never fail. If it does, say so."""
    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)

    class _Hostile:
        def __iter__(self):
            raise AttributeError("no layers here")

    widget.viewer.layers = _Hostile()
    with caplog.at_level(logging.WARNING, logger="napari_nd2_loader"):
        assert widget._plugin_layers() == []

    assert any("layer list" in record.getMessage() for record in caplog.records), caplog.records
    widget.viewer.layers = viewer.layers if not isinstance(viewer.layers, _Hostile) else None


# --- what a failed construction must not leave behind ------------------------
#
# closeEvent is the only other thing that releases the three viewer listeners,
# and it never runs for a widget that was never handed to anybody. So a build
# that raises past its own connects has to let go of them itself.
#
# Counts are RELATIVE to a fresh viewer, because the absolute numbers are
# napari's own registrations and a version bump would move them for a reason
# that is not this. One control below records what they were on napari 0.7.0.
#
# The exception is held on purpose. napari's own error path holds it, in the
# notification it builds from it, so the orphaned widget stays reachable from
# the signals it connected to and its callbacks go on running.


def _viewer_listener_counts(viewer) -> tuple[int, int, int]:
    """The three viewer-owned signals ``_build`` connects to."""
    return (
        len(viewer.layers.selection.events.callbacks),
        len(viewer.layers.events.inserted.callbacks),
        len(viewer.layers.events.removed.callbacks),
    )


def _boom(*_args, **_kwargs):
    raise RuntimeError("injected failure")


def _build_and_hold_the_failure(viewer, held: list) -> None:
    """Construct, expect the injected failure, and keep it as napari keeps it."""
    try:
        ND2ReaderWidget(viewer)
    except RuntimeError as exc:
        held.append(exc)
    else:
        raise AssertionError("the injected failure did not reach the caller")


class TestAFailedConstructionLeavesNothingOnTheViewer:
    def test_a_built_widget_adds_exactly_one_listener_to_each(self, qtbot) -> None:
        """The control, and the one place the absolute numbers are written down.

        Measured on napari 0.7.0: a bare ViewerModel carries nothing on the
        selection group and three of napari's own on each of inserted and
        removed. The panel adds one selection listener and TWO on each of the
        other two, the annotation warning and the preview under Update. Without
        this, every assertion below could pass on a widget that connects nothing
        at all.

        A third on each of inserted and removed belongs to the display rules
        (``_display.watch``), which follow the VIEWER and not the dock: a drop
        with the dock closed still gets its base and its gallery. It is
        connected once per viewer, so a second panel adds none, and it stays
        when the panel closes, by design.
        """
        viewer = ViewerModel()
        assert _viewer_listener_counts(viewer) == (0, 3, 3)

        widget = ND2ReaderWidget(viewer)
        qtbot.addWidget(widget)
        assert _viewer_listener_counts(viewer) == (1, 6, 6)

        second = ND2ReaderWidget(viewer)
        qtbot.addWidget(second)
        assert _viewer_listener_counts(viewer) == (2, 8, 8)
        second.close()

        widget.close()
        assert _viewer_listener_counts(viewer) == (0, 4, 4)

    @pytest.mark.parametrize("step", ["_update_layer_state_label", "_refresh_annotation_warning", "_rebuild_file_rows"])
    def test_a_failure_after_the_connects_leaves_nothing(self, qtbot, monkeypatch, step) -> None:
        """Each call in the tail of ``_build``, in turn.

        The count is checked before any collection, so garbage collection is
        not what put it right, and again after two, which free nothing: the
        orphan is still reachable from the signal and from the held exception.
        """
        viewer = ViewerModel()
        before = _viewer_listener_counts(viewer)
        monkeypatch.setattr(ND2ReaderWidget, step, _boom)
        held: list = []

        _build_and_hold_the_failure(viewer, held)

        assert _viewer_listener_counts(viewer) == before, f"a failure in {step} left listeners behind"
        gc.collect()
        gc.collect()
        assert _viewer_listener_counts(viewer) == before, "collection moved the count, so the cleanup was not explicit"

    @pytest.mark.parametrize("emitter", ["inserted", "removed"])
    def test_a_connect_that_raises_after_an_earlier_one_succeeded_leaves_nothing(self, qtbot, emitter) -> None:
        """No method of ours runs between the connects, so a connect is the only failure there.

        Only AttributeError and TypeError are caught, and
        ``test_an_unexpected_failure_in_the_connect_is_not_caught_at_all`` pins
        that anything else reaches the caller. This is its other half: what
        reaches the caller must not leave a half-connected widget on the viewer.
        """
        viewer = ViewerModel()
        before = _viewer_listener_counts(viewer)
        getattr(viewer.layers.events, emitter).connect = _boom
        held: list = []

        _build_and_hold_the_failure(viewer, held)

        assert _viewer_listener_counts(viewer) == before, f"a failure in the {emitter} connect left listeners behind"

    def test_a_layer_list_connect_that_is_caught_also_leaves_nothing(self, qtbot, caplog) -> None:
        """The one that survives a close, because it produces no exception at all.

        ``removed.connect`` raising a TypeError is caught on purpose, and the
        widget builds. Forgetting the emitter before letting go of it leaves
        ``inserted`` connected with nothing able to release it for the life of
        the viewer, and the only sign is one line in the log.
        """
        viewer = ViewerModel()
        before = _viewer_listener_counts(viewer)

        def _refuses(_callback):
            raise TypeError("connect signature disagrees")

        viewer.layers.events.removed.connect = _refuses
        with caplog.at_level(logging.WARNING, logger="napari_nd2_loader"):
            widget = ND2ReaderWidget(viewer)
        qtbot.addWidget(widget)

        assert any("layer list" in record.getMessage() for record in caplog.records), caplog.records
        assert _viewer_listener_counts(viewer)[1] == before[1], "inserted was connected and stranded"
        widget.close()
        assert _viewer_listener_counts(viewer) == before

    def test_a_failed_build_a_close_and_a_reopen_accumulate_nothing(self, qtbot, monkeypatch) -> None:
        """Three rounds on ONE viewer, which is what napari gives a docked plugin.

        There is no close for the failed build. Nobody was handed a widget to
        close, and that is the whole mechanism.
        """
        viewer = ViewerModel()
        # The first successful build connects the display rules' per-viewer
        # watcher, which stays for the life of the viewer and is connected once,
        # so the resting state is measured with it in.
        first = ND2ReaderWidget(viewer)
        qtbot.addWidget(first)
        first.close()
        before = _viewer_listener_counts(viewer)
        held: list = []

        for _ in range(3):
            with monkeypatch.context() as patched:
                patched.setattr(ND2ReaderWidget, "_rebuild_file_rows", _boom)
                _build_and_hold_the_failure(viewer, held)
            assert _viewer_listener_counts(viewer) == before

            widget = ND2ReaderWidget(viewer)
            qtbot.addWidget(widget)
            # Element by element. A tuple comparison is lexicographic, so a
            # widget that connected only the first of the three would pass it.
            assert all(now > was for now, was in zip(_viewer_listener_counts(viewer), before, strict=True)), (
                "the reopened widget connected nothing"
            )
            widget.close()
            assert _viewer_listener_counts(viewer) == before

        assert _viewer_listener_counts(viewer) == before
