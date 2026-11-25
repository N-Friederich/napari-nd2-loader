"""Narrow properties of the panel that the ordinary path tests do not reach.

Rollback after a load that fails part way, units on an uncalibrated axis, a
``Path`` carried through the reader, both halves of the path-anchoring guard, a
selection that comes back short, and the sample fetcher's leftovers. Each is one
code path rather than a scenario, which is why they sit together here rather than
in the topical file for each.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from napari.components import ViewerModel

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader import _settings, get_reader
from napari_nd2_loader._reader import reader_function
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file


def _widget(qtbot, monkeypatch, shape=(2, 2, 8, 6), axes=("P", "C", "Y", "X"), *, viewer=None, voxel=(2.0, 0.5, 0.5)):
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(np.zeros(shape, np.uint16), axes, voxel=voxel, channel_names=("a", "b")),
    )
    viewer = viewer if viewer is not None else FakeViewer()
    made = ND2ReaderWidget(viewer)
    qtbot.addWidget(made)
    made.set_path("/data/sample.nd2")
    made._set_all_positions(True)
    made._set_all_channels(True)
    made._memory_eager_radio.setChecked(True)
    return made, viewer


class TestRollbackIsWhatItPromises:
    """`_add_planned_layers` says the viewer is as it was. It has to be."""

    def test_a_layer_inserted_by_an_add_that_then_raises_is_still_taken_back(self, qtbot, monkeypatch) -> None:
        """The orphan case: the layer never reached the list the rollback walked."""
        widget, viewer = _widget(qtbot, monkeypatch)
        real = viewer.add_image
        calls = {"n": 0}

        def _insert_then_raise(*a, **k):
            calls["n"] += 1
            layer = real(*a, **k)
            if calls["n"] == 3:
                raise RuntimeError("a listener on layers.events.inserted raised")
            return layer

        viewer.add_image = _insert_then_raise
        notes: list[str] = []
        widget._notify = notes.append

        widget._load_into_napari()

        assert list(viewer.layers) == [], "an inserted-then-failed layer was left behind"
        assert "3 of 4" in notes[-1], notes[-1]

    def test_a_removal_that_raises_something_unexpected_is_still_caught(self, qtbot, monkeypatch) -> None:
        """The rollback has to survive a removal that raises, and keep going.

        Two layers are added before the load fails, so there really are two to
        take back. The first removal raises something no caller predicted and the
        second must still be attempted, and the count the user is given must be
        what went rather than what was asked for.
        """
        widget, viewer = _widget(qtbot, monkeypatch)
        real_add, real_remove = viewer.add_image, viewer.layers.remove
        calls, state = {"n": 0}, {"n": 0}

        def _fail_on_third(*a, **k):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("nope")
            return real_add(*a, **k)

        def _stubborn(layer):
            state["n"] += 1
            if state["n"] == 1:
                raise RecursionError("napari said no in a way nobody predicted")
            return real_remove(layer)

        viewer.add_image = _fail_on_third
        viewer.layers.remove = _stubborn
        notes: list[str] = []
        widget._notify = notes.append

        widget._load_into_napari()  # must not raise

        assert state["n"] == 2, "the second removal was never attempted"
        assert "1 of 4" in notes[-1], notes[-1]
        assert "1 could not be removed and are still there" in notes[-1], notes[-1]
        assert len(viewer.layers) == 1, "only the layer that refused to go may remain"

    def test_the_count_in_the_message_is_what_was_really_removed(self, qtbot, monkeypatch) -> None:
        widget, viewer = _widget(qtbot, monkeypatch)
        real = viewer.add_image
        calls = {"n": 0}

        def _fail_on_third(*a, **k):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("no")
            return real(*a, **k)

        viewer.add_image = _fail_on_third
        notes: list[str] = []
        widget._notify = notes.append

        widget._load_into_napari()

        assert "2 of 4" in notes[-1], notes[-1]
        assert "as it was" in notes[-1]

    def test_the_previous_selection_is_put_back(self, qtbot, monkeypatch) -> None:
        """The units control resolves its group from the selection.

        A rollback that leaves the selection cleared silently retargets those
        buttons at whatever the viewer resolves to instead.

        The second load fails on its THIRD layer, not its first: napari selects
        every layer it adds, so a load that adds nothing never moves the
        selection and there is nothing for the restore to put back.
        """
        widget, viewer = _widget(qtbot, monkeypatch, viewer=ViewerModel())
        widget._notify = lambda _m: None
        widget._load_into_napari()
        first = list(viewer.layers)
        viewer.layers.selection.select_only(first[0])
        before = (list(viewer.layers.selection), viewer.layers.selection.active)

        # A real ViewerModel is a pydantic model and refuses attribute assignment,
        # so the refusal goes on the class for the duration of the test.
        real, calls = type(viewer).add_image, {"n": 0}

        def _fail_on_third(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("no")
            return real(self, *a, **k)

        monkeypatch.setattr(type(viewer), "add_image", _fail_on_third, raising=True)
        widget._load_into_napari()

        assert calls["n"] == 3, "the second load must add layers before it fails"

        assert list(viewer.layers) == first, "the earlier load must be untouched"
        assert list(viewer.layers.selection) == before[0]
        assert viewer.layers.selection.active is before[1]


class TestUnitsFollowTheCalibration:
    """Not the axis name. An uncalibrated Z is not micrometres."""

    def test_an_uncalibrated_spatial_axis_is_not_labelled_microns(self, qtbot, monkeypatch) -> None:
        _settings.set_use_physical_scale(True)
        try:
            widget, viewer = _widget(
                qtbot, monkeypatch, (4, 8, 6), ("Z", "Y", "X"), viewer=ViewerModel(), voxel=(None, 0.5, 0.5)
            )
            widget._units_physical_radio.setChecked(True)
            widget._notify = lambda _m: None
            widget._load_into_napari()
            layer = viewer.layers[0]
            widget._sync_layer_units([layer], True)
        finally:
            _settings.reset_for_testing()

        units = tuple(str(u) for u in layer.units)
        assert layer.metadata["physical_scale"][0] is None
        assert units[0] == "pixel", f"Z has no calibration, so it is not micrometres: {units}"
        assert units[1:] == ("micrometer", "micrometer"), units


class TestTheReaderKeepsThePathItAccepted:
    def test_a_path_object_is_read_rather_than_dropped(self, tmp_path) -> None:
        """A Path survives the whole way through: it reaches the file and comes back as layers."""
        sample = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader" / "header_test1.nd2"
        if not sample.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")

        assert get_reader(sample) is not None
        layers = reader_function(sample)
        assert len(layers) == 2
        assert layers[0][0].shape[0] == 7


class TestTheAnchoringGuardCoversWhatItCatches:
    def test_a_null_byte_in_the_path_is_reported_rather_than_raised(self, qtbot, monkeypatch) -> None:
        """The ValueError comes from stamp_file's os.stat, not from absolute_path.

        ``absolute_path`` is ``abspath(expanduser(...))`` and hands a null byte
        straight back, because resolve is deliberately not used. What raises is
        the stat that stamps the file, and what catches it is set_path's broad
        guard around the metadata read: a ValueError is not an OSError, so
        without that guard set_path is a traceback naming no file, which is the
        thing set_path exists to prevent.
        """
        widget, _ = _widget(qtbot, monkeypatch)
        notes: list[str] = []
        widget._notify = notes.append

        widget.set_path("/data/sam\x00ple.nd2")  # must not raise

        assert notes, "a refusal that says nothing is the failure mode this replaces"
        assert "sam\x00ple.nd2" in notes[-1], notes[-1]

    def test_an_anchoring_step_that_raises_is_reported_rather_than_raised(self, qtbot, monkeypatch) -> None:
        """The other half of the guard, forced, because no path reaches it here.

        expanduser raises RuntimeError where a "~user" has no home to look up,
        and that is the case set_path's ``except RuntimeError`` is for. It cannot
        be provoked with a path: ``abspath(expanduser("~nosuchuser/sample.nd2"))``
        returns the string unchanged and raises nothing, so a test written around
        such a path exercises no guard and passes with the guard removed. The
        failure goes in at the call site instead.
        """
        widget, _ = _widget(qtbot, monkeypatch)
        widget._notify = lambda _m: None
        typed = "~nosuchuser_napari_nd2_loader/sample.nd2"

        def _no_home(_path):
            raise RuntimeError("could not determine the home directory of '~nosuchuser_napari_nd2_loader'")

        monkeypatch.setattr(widget_module, "absolute_path", _no_home)

        widget.set_path(typed)  # must not raise

        assert widget._file_edit.text() == typed, "a path that cannot be anchored keeps the text as typed"


class TestAPartialSelectionIsNotSilent:
    def test_fewer_layers_than_asked_for_says_so(self, qtbot, monkeypatch) -> None:
        """The two `continue` branches drop a position or a channel with no exception."""
        widget, viewer = _widget(qtbot, monkeypatch)
        notes: list[str] = []
        widget._notify = notes.append
        real = widget._position_channel_arrays_from_data

        def _short(data, axes):
            pos_map, array_axes = real(data, axes)
            pos_map.pop(1, None)  # the file no longer has the second position
            return pos_map, array_axes

        widget._position_channel_arrays_from_data = _short
        widget._load_into_napari()

        assert len(viewer.layers) == 2
        assert any("2 of the 4" in n for n in notes), notes


class TestTheFetcherLeavesNoLitter:
    def test_an_abandoned_part_file_is_swept_on_the_next_run(self, tmp_path) -> None:
        """A run killed outright never reaches the cleanup, so the next one does it."""
        import sys

        downloader = sys.modules.get("download_samples")
        if downloader is None:
            import importlib.util

            script = Path(__file__).resolve().parent.parent / "scripts" / "download_samples.py"
            spec = importlib.util.spec_from_file_location("download_samples", script)
            downloader = importlib.util.module_from_spec(spec)
            sys.modules["download_samples"] = downloader
            spec.loader.exec_module(downloader)

        payload = b"content" * 50
        import hashlib

        sample = downloader.Sample(
            name="s.nd2",
            url="https://example.invalid/s.nd2",
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            description="",
        )
        (tmp_path / ".s.nd2.dead0.part").write_bytes(b"junk from a killed run")
        (tmp_path / ".s.nd2.dead1.part").write_bytes(b"more junk")

        downloader.download(sample, tmp_path, fetch=lambda url, into: into.write(payload))

        assert sorted(p.name for p in tmp_path.iterdir()) == ["s.nd2"]
