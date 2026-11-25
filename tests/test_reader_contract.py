"""The reader returns real layers, and what it returns is the contract.

Everything here runs against a real ``ViewerModel`` and, where a real file is
needed, against the real ND2 the sample fetcher retrieves. The stand-ins cannot
answer these questions: how napari splits a multi-file drop, whether a tuple
napari will accept was built, and what a lazy array is.

napari initialises npe2 from ``napari.Viewer.__init__`` and from its CLI, never
from ``ViewerModel`` (napari/viewer.py:66, napari/plugins/__init__.py:37), so a
bare script has to discover plugins itself and so does this module.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import nd2
import numpy as np
import pytest
from napari.components import ViewerModel

from napari_nd2_loader import LazyUnavailableError, get_reader
from napari_nd2_loader import _reader as reader_module
from napari_nd2_loader._core import read_file_facts
from napari_nd2_loader._reader import reader_function
from napari_nd2_loader._registry import METADATA_KEY

SAMPLE = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader" / "header_test1.nd2"

needs_sample = pytest.mark.skipif(
    not SAMPLE.exists(),
    reason="run scripts/download_samples.py for the real ND2 these need",
)


@pytest.fixture(scope="module", autouse=True)
def _plugins():
    """What napari.Viewer.__init__ does, which ViewerModel does not."""
    from napari.plugins import _initialize_plugins

    _initialize_plugins()


@pytest.fixture
def two_files(tmp_path):
    if not SAMPLE.exists():
        pytest.skip("needs the real sample")
    first, second = tmp_path / "one.nd2", tmp_path / "two.nd2"
    shutil.copy(SAMPLE, first)
    shutil.copy(SAMPLE, second)
    return str(first), str(second)


class TestWhatGetReaderClaims:
    def test_it_claims_nd2_in_either_case(self) -> None:
        assert get_reader("/data/x.nd2") is not None
        assert get_reader("/data/x.ND2") is not None
        assert get_reader("/data/x.Nd2") is not None

    def test_it_declines_anything_else(self) -> None:
        assert get_reader("/data/x.tif") is None
        assert get_reader("/data/x") is None
        assert get_reader(42) is None

    def test_a_mixed_list_is_declined_whichever_way_round_it_comes(self) -> None:
        """The decision is over the whole list, so it cannot turn on which entry comes first."""
        assert get_reader(["/a.nd2", "/b.tif"]) is None
        assert get_reader(["/b.tif", "/a.nd2"]) is None
        assert get_reader(["/a.nd2", "/b.nd2"]) is not None

    def test_an_empty_list_is_declined(self) -> None:
        assert get_reader([]) is None

    def test_it_opens_no_file_and_imports_nothing_heavy(self) -> None:
        """It runs for every dropped file, so it stays free."""
        import sys

        before = set(sys.modules)
        assert get_reader("/definitely/absent.nd2") is not None
        assert set(sys.modules) - before == set()


@needs_sample
class TestWhatOneFileBecomes:
    def test_every_channel_becomes_its_own_scalar_layer(self) -> None:
        facts = read_file_facts(str(SAMPLE))
        layers = reader_function(str(SAMPLE))

        assert len(layers) == int(facts.sizes["C"])
        assert all(isinstance(entry, tuple) and len(entry) == 3 for entry in layers)
        for _data, meta, kind in layers:
            assert kind == "image"
            assert meta["rgb"] is False

    def test_every_t_and_z_survives(self) -> None:
        facts = read_file_facts(str(SAMPLE))
        data, meta, _ = reader_function(str(SAMPLE))[0]

        assert tuple(meta["axis_labels"]) == ("T", "Z", "Y", "X")
        assert data.shape == (facts.sizes["T"], facts.sizes["Z"], facts.sizes["Y"], facts.sizes["X"])

    def test_it_loads_in_pixel_coordinates(self) -> None:
        _data, meta, _ = reader_function(str(SAMPLE))[0]
        assert tuple(meta["scale"]) == (1.0, 1.0, 1.0, 1.0)
        assert meta["metadata"][METADATA_KEY]["coordinate_mode"] == "pixel"

    def test_it_records_what_the_file_measured_without_applying_it(self) -> None:
        """So the widget can switch to microns later without reopening anything."""
        _data, meta, _ = reader_function(str(SAMPLE))[0]
        physical = meta["metadata"]["physical_scale"]
        assert physical[0] is None, "T has no physical size"
        assert physical[1] == pytest.approx(0.5)
        assert physical[2] == pytest.approx(0.12863494437945)

    def test_the_layers_are_named_after_the_file_and_the_channel(self) -> None:
        """By channel, not by position in the returned list, which is upside down."""
        named = {
            meta["metadata"][METADATA_KEY]["channel_index"]: meta["name"]
            for _d, meta, _k in reader_function(str(SAMPLE))
        }
        assert named == {0: "header_test1_PSM_GFP", 1: "header_test1_Jonas_DIC"}

    def test_the_default_is_lazy_for_a_time_series(self) -> None:
        import dask.array as da

        data, _meta, _k = reader_function(str(SAMPLE))[0]
        assert isinstance(data, da.Array), f"expected a lazy array, got {type(data).__name__}"

    def test_every_layer_carries_the_same_load_id(self) -> None:
        records = [meta["metadata"][METADATA_KEY] for _d, meta, _k in reader_function(str(SAMPLE))]
        assert len({r["load_id"] for r in records}) == 1
        # Source order. What the reader RETURNS is the plugin's public shape and
        # is not bent to fix a display. The layer list is turned the right way up
        # afterwards, by the bridge, on the layers themselves. See
        # napari_nd2_loader._files.reverse_in_place.
        assert [r["channel_index"] for r in records] == [0, 1]
        assert all(r["position_index"] == 0 for r in records)


@needs_sample
class TestThroughNapari:
    def test_open_adds_the_layers(self) -> None:
        viewer = ViewerModel()
        added = viewer.open(str(SAMPLE), plugin="napari-nd2-loader")

        assert len(added) == 2
        assert len(viewer.layers) == 2
        assert [layer.ndim for layer in viewer.layers] == [4, 4]
        # A layer that cannot be sliced is not a loaded file.
        plane = np.asarray(viewer.layers[0].data[0, 0])
        assert plane.shape == (520, 696)
        assert plane.dtype == np.uint16

    def test_two_files_dropped_together_both_load(self, two_files) -> None:
        """napari calls the reader once per file, and each call is a load of its own."""
        first, second = two_files
        viewer = ViewerModel()
        viewer.open([first, second], stack=False, plugin="napari-nd2-loader")

        assert len(viewer.layers) == 4
        # viewer.layers in the order the readers yielded, each file's channels in
        # source order. Nothing reorders them, because no ticket seals: a
        # ViewerModel opened from a test is not a captured GUI viewer, so the
        # bridge never sees this read. The reorder is pinned where it happens,
        # in TestTheBridgePutsTheListTheRightWayUp.
        assert [layer.name for layer in viewer.layers] == [
            "one_PSM_GFP",
            "one_Jonas_DIC",
            "two_PSM_GFP",
            "two_Jonas_DIC",
        ]
        # Each file is its own group.
        ids = [layer.metadata[METADATA_KEY]["load_id"] for layer in viewer.layers]
        assert len(set(ids)) == 2
        assert ids[0] == ids[1] and ids[2] == ids[3]

    def test_a_shift_drop_is_refused_and_leaves_nothing_behind(self, two_files) -> None:
        first, second = two_files
        viewer = ViewerModel()

        with pytest.raises(ValueError, match=r"does not combine.*Open them separately"):
            viewer.open([first, second], stack=True, plugin="napari-nd2-loader")

        assert list(viewer.layers) == []


class TestFailureIsLoudAndClean:
    def test_a_truncated_file_raises_rather_than_returning_half_a_load(self, tmp_path) -> None:
        if not SAMPLE.exists():
            pytest.skip("needs the real sample")
        cut = tmp_path / "cut.nd2"
        cut.write_bytes(SAMPLE.read_bytes()[:100_000])
        with pytest.raises(OSError):
            reader_function(str(cut))

    def test_a_non_path_raises_rather_than_returning_nothing(self) -> None:
        with pytest.raises(ValueError, match="not a filesystem path"):
            reader_function([42])

    @needs_sample
    def test_no_file_handle_is_left_open(self) -> None:
        """napari closes nothing a reader opened, so the reader closes its own."""
        import gc

        import psutil

        process = psutil.Process()
        before = {f.path for f in process.open_files() if f.path.endswith(".nd2")}
        layers = reader_function(str(SAMPLE))
        del layers
        gc.collect()
        after = {f.path for f in process.open_files() if f.path.endswith(".nd2")}

        assert after == before, f"left open: {after - before}"

    def test_the_lazy_failure_exception_is_public_and_documented(self) -> None:
        """A user sees this one, so it is exported and it explains itself."""
        import napari_nd2_loader

        assert napari_nd2_loader.LazyUnavailableError is LazyUnavailableError
        assert issubclass(LazyUnavailableError, RuntimeError)
        assert LazyUnavailableError.__doc__ and "lazily" in LazyUnavailableError.__doc__


@needs_sample
class TestTheBatchIsValidatedBeforeAnyOfItIsReturned:
    """napari does not roll back a partially inserted batch."""

    def test_a_malformed_tuple_stops_the_whole_batch(self, monkeypatch) -> None:
        import napari_nd2_loader._reader as reader_module

        real = reader_module._layer_tuple
        calls = {"n": 0}

        def _break_the_second(*a, **k):
            calls["n"] += 1
            entry = real(*a, **k)
            if calls["n"] == 2:
                data, meta, kind = entry
                return (data[0], meta, kind)  # one dimension short of its labels
            return entry

        monkeypatch.setattr(reader_module, "_layer_tuple", _break_the_second)

        with pytest.raises(OSError, match="dimensions"):
            reader_function(str(SAMPLE))


class TestTheReaderIsQtFree:
    def test_importing_it_pulls_in_no_qt(self) -> None:
        """It runs headless, in npe2 on its own, and under a CLI with no display."""
        import sys
        import subprocess

        code = "import sys; import napari_nd2_loader._reader as r; print('qtpy' in sys.modules, 'PyQt6' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ})
        assert out.stdout.strip() == "False False", out.stdout + out.stderr


def _patched_copy(tmp_path, name: str, before: bytes, after: bytes, source=None):
    """A copy of the sample with one metadata string swapped, same byte length.

    nd2 has no writer, so a file with duplicate, empty or non-ASCII channel names
    cannot be built from nothing. A modern ND2 stores its metadata as plain XML
    inside the file, and replacing the contents of one ``value="..."`` attribute
    with something of the same byte length leaves every chunk offset where it
    was. The pixel payload is checked below to prove that.

    Only the modern format. A legacy JPEG2000-era file stores names elsewhere and
    this technique says nothing about it.
    """
    if len(before) != len(after):
        raise AssertionError(f"{before!r} and {after!r} differ in length, which would move every offset")
    target = tmp_path / name
    raw = (source or SAMPLE).read_bytes()
    if before not in raw:
        pytest.skip("the sample does not carry the expected metadata string")
    target.write_bytes(raw.replace(before, after))
    return target


@needs_sample
class TestGroundTruthIsNd2:
    """nd2 itself is the only authority on what the file holds."""

    def test_the_pixels_are_the_ones_nd2_returns(self) -> None:
        """Pixels and dtype compared against the handle, not written out.

        assert_array_equal ignores dtype, so the dtype is checked on its own.
        uint16 is also the fallback when the attributes cannot be read, so a
        literal cannot tell the two apart."""

        with nd2.ND2File(str(SAMPLE)) as handle:
            axes = list(handle.sizes.keys())
            whole = handle.asarray()
            expected_dtype = handle.dtype

        c_index = axes.index("C")
        layers = reader_function(str(SAMPLE))
        assert len(layers) == whole.shape[c_index]

        for data, meta, _kind in layers:
            channel = meta["metadata"][METADATA_KEY]["channel_index"]
            expected = np.take(whole, channel, axis=c_index)
            np.testing.assert_array_equal(np.asarray(data), expected)
            assert np.asarray(data).dtype == expected_dtype

        first = np.asarray(layers[0][0])
        second = np.asarray(layers[1][0])
        assert not np.array_equal(first, second), "identical channels would make the comparison prove nothing"


@needs_sample
class TestBlankChannelsAreNotLoaded:
    """The default is the first position and the channels that were acquired.

    Loading every channel and hiding the blank ones is clutter rather than
    order: eight rows in the layer list with four of them showing nothing.
    Skipping them is the same class of default as taking the first of ten
    positions. It is undone with one click, the panel still lists every channel
    the file has, and the load says what it left out.

    The name test is exact and never a substring. A channel called Nonesuch is
    not a blank.
    """

    @staticmethod
    def _with_channel_names(monkeypatch, names):
        """The real file, described with the channel names this test needs."""
        real = reader_module.read_file_facts

        def doctored(path):
            return real(path)._replace(channel_names=list(names))

        monkeypatch.setattr(reader_module, "read_file_facts", doctored)

    @pytest.mark.parametrize(
        "name",
        [
            "Blank",
            "blank",
            "BLANK",
            "  Blank  ",
            "",
            # Both words are matched the same way, without case and whole.
            # NIS-Elements writes "black" for a channel taken with no probe.
            "Black",
            "black",
            "BLACK",
            "BlAcK",
            "  Black  ",
        ],
    )
    def test_the_names_that_count_as_blank(self, monkeypatch, name) -> None:
        self._with_channel_names(monkeypatch, (name, "Jonas_DIC"))

        assert [entry[1]["metadata"][METADATA_KEY]["channel_index"] for entry in reader_function(str(SAMPLE))] == [1]

    @pytest.mark.parametrize(
        "name",
        [
            "Nonesuch",
            "Background subtracted",
            "Emptying",
            "blanket",
            "GFP",
            # The sample's own name: a real acquisition name is not a blank.
            "PSM_GFP",
            # Names a lab gives a channel it means to keep. Leaving acquired data
            # out of the default load because of what somebody called it is the
            # worse failure of the two.
            "Background",
            "background",
            "Empty",
            "empty",
            "None",
            "none",
            "Unnamed",
            # Near misses on "black". Whole names only, so a name that merely
            # starts with or contains it is an ordinary name.
            "Blackout",
            "blackout",
            "Black level",
            "Blackman",
            "nonblack",
        ],
    )
    def test_the_names_that_do_not(self, monkeypatch, name) -> None:
        self._with_channel_names(monkeypatch, (name, "Jonas_DIC"))

        assert len(reader_function(str(SAMPLE))) == 2, name

    @pytest.mark.parametrize(
        ("names", "loaded", "asked_for"),
        [
            # Every channel reads blank: the rule has nothing useful to say, so
            # it says nothing at all and the escape branch loads them all.
            (("Blank", "blank"), 2, [2]),
            # The second word in the set, and both words together. NIS-Elements
            # writes "black" for a channel taken with no probe.
            (("Black", "Jonas_DIC"), 1, [1]),
            (("BLACK", "blank"), 2, [2]),
            # A near miss on each word, which must be loaded like any other name.
            (("Blackout", "blanket"), 2, [2]),
            # The other side of the same line: a real blank comes out and the
            # file is sized for what survives.
            (("Blank", "Jonas_DIC"), 1, [1]),
        ],
    )
    def test_the_memory_strategy_is_resolved_for_every_channel_it_will_read(
        self, monkeypatch, names, loaded, asked_for
    ) -> None:
        """`resolve_strategy` is asked about the channels the read will produce, blanks already out.

        The escape branch puts every channel back, so a file whose every channel
        reads blank has to have its decision taken for all of them. A decision
        taken for one channel and a read done for many is an eager read several
        times the size it was sized for, which is a MemoryError rather than the
        lazy fallback the decision would have chosen.
        """
        self._with_channel_names(monkeypatch, names)
        asked: list[int] = []
        real = reader_module.resolve_strategy

        def spy(facts, *, positions=1, channels=1):
            asked.append(channels)
            return real(facts, positions=positions, channels=channels)

        monkeypatch.setattr(reader_module, "resolve_strategy", spy)

        layers = reader_function(str(SAMPLE))

        assert len(layers) == loaded, f"{names} loaded {len(layers)} channels and {loaded} were expected"
        assert asked == asked_for, f"the strategy was resolved for {asked} channels and {loaded} were read"

    def test_a_black_channel_beside_a_stain_loads_only_the_stain(self, monkeypatch) -> None:
        """The first two channel names of `StainingA_SphereCtrl_006.nd2`.

        NIS-Elements writes `Black` for its planes taken with no probe.
        Two names and not its four, because the stand-in here has two channels
        and the name list is read against the arrays the file really has. The
        full four-name order is pinned on the panel side, in
        `test_widget_internals.py`.
        """
        self._with_channel_names(monkeypatch, ("Black", "mCherry"))

        layers = reader_function(str(SAMPLE))

        indices = [entry[1]["metadata"][METADATA_KEY]["channel_index"] for entry in layers]
        assert indices == [1], f"a drop must load mCherry and nothing else, got {indices}"

    def test_the_all_blank_exception_is_one_flag_and_a_drop_still_loads_something(self, monkeypatch) -> None:
        """Flipped off, the reader has nothing left to load and puts it all back.

        napari needs at least one layer out of a read, so the strict rule cannot
        reach the canvas however `_ALL_BLANK_LOADS_EVERY_CHANNEL` is set.
        Flipping it must not make a drop load nothing.
        """
        monkeypatch.setattr(reader_module, "_ALL_BLANK_LOADS_EVERY_CHANNEL", False)
        self._with_channel_names(monkeypatch, ("Blank", "blank"))

        layers = reader_function(str(SAMPLE))

        indices = [entry[1]["metadata"][METADATA_KEY]["channel_index"] for entry in layers]
        assert indices == [0, 1], f"a drop of an all-blank file must still load something, got {indices}"

    def test_the_all_blank_test_is_not_a_count(self, monkeypatch) -> None:
        """Two channels, three names, two of them blank.

        A count of blanks against the C size reaches it here although channel 1
        is not blank, which would switch the rule off and load a channel named
        Blank with no notification at all. `_safe_channel_names` pads and
        truncates so no real file arrives in this state, but that is an
        invariant one module away.
        """
        self._with_channel_names(monkeypatch, ("Blank", "cy5", "Blank"))

        layers = reader_function(str(SAMPLE))

        indices = [entry[1]["metadata"][METADATA_KEY]["channel_index"] for entry in layers]
        assert indices == [1], f"channel 0 is named Blank and was loaded anyway: {indices}"

    def test_the_snapshot_says_which_channels_were_loaded_and_which_were_not(self, monkeypatch) -> None:
        """The panel ticks from this, so the first Update finds no difference."""
        from napari_nd2_loader._reader import _collector

        self._with_channel_names(monkeypatch, ("Blank", "Jonas_DIC"))
        collected: list = []
        token = _collector.set(collected)
        try:
            reader_function(str(SAMPLE))
        finally:
            _collector.reset(token)

        assert collected[0].snapshot["loaded_channels"] == [1]
        assert collected[0].snapshot["skipped_channels"] == [0]

    def test_the_memory_strategy_is_resolved_for_what_is_actually_loaded(self, monkeypatch) -> None:
        """Deciding it for eight channels and then loading four is the wrong sum."""
        from napari_nd2_loader._core import read_file_facts, resolve_strategy

        facts = read_file_facts(str(SAMPLE))
        one = resolve_strategy(facts, positions=1, channels=1, free_bytes=1 << 40)
        two = resolve_strategy(facts, positions=1, channels=2, free_bytes=1 << 40)

        assert two.eager_bytes == 2 * one.eager_bytes, "the figure moves with the channel count"


@needs_sample
class TestTheBridgePutsTheListTheRightWayUp:
    """The reader yields source order and the group is turned over afterwards.

    Reversing what the reader RETURNS would make a script's ``viewer.open`` give
    back the last channel first, which is an API wart paid by every caller to fix
    a display for one. So the returned list is source order and the layer LIST is
    reversed in place, by identity, with the public move API.
    """

    def _sealed(self, path=None):
        """A read whose ticket completes, which is what a drop does."""
        from napari_nd2_loader._core import read_file_facts
        from napari_nd2_loader._registry import tickets

        target = str(path or SAMPLE)
        facts = read_file_facts(target)
        viewer = ViewerModel()
        entries = reader_function(target)
        load_id = entries[0][1]["metadata"][METADATA_KEY]["load_id"]
        tickets.open(viewer, load_id, target, facts.as_snapshot(), [entry[0] for entry in entries])
        for data, meta, kind in entries:
            tickets.offer(viewer, viewer._add_layer_from_data(data, meta, kind)[0])
        return viewer, entries

    @staticmethod
    def _channels_top_to_bottom(viewer):
        return [
            layer.metadata[METADATA_KEY]["channel_index"]
            for layer in reversed(list(viewer.layers))
            if METADATA_KEY in (layer.metadata or {})
        ]

    def test_the_user_reads_source_order_top_to_bottom(self) -> None:
        """The half the panel shows, after the ticket sealed. The half a script
        sees is in TestWhatOneFileBecomes.test_every_layer_carries_the_same_load_id."""
        viewer, _entries = self._sealed()

        assert self._channels_top_to_bottom(viewer) == [0, 1]

    def test_a_foreign_layer_keeps_its_exact_index(self) -> None:
        from napari_nd2_loader._core import read_file_facts
        from napari_nd2_loader._registry import tickets

        viewer = ViewerModel()
        below = viewer.add_image(np.zeros((4, 6), np.uint16), name="theirs below")
        facts = read_file_facts(str(SAMPLE))
        entries = reader_function(str(SAMPLE))
        load_id = entries[0][1]["metadata"][METADATA_KEY]["load_id"]
        tickets.open(viewer, load_id, str(SAMPLE), facts.as_snapshot(), [entry[0] for entry in entries])
        for data, meta, kind in entries:
            tickets.offer(viewer, viewer._add_layer_from_data(data, meta, kind)[0])

        assert viewer.layers[0] is below, "a layer that is not ours was moved"
        assert self._channels_top_to_bottom(viewer) == [0, 1]

    def test_the_reorder_inserts_and_removes_nothing(self) -> None:
        """Slice assignment would, and the bridge listens on inserted."""
        from napari_nd2_loader._core import read_file_facts
        from napari_nd2_loader._files import reverse_in_place
        from napari_nd2_loader._registry import tickets

        viewer = ViewerModel()
        facts = read_file_facts(str(SAMPLE))
        entries = reader_function(str(SAMPLE))
        load_id = entries[0][1]["metadata"][METADATA_KEY]["load_id"]
        tickets.open(viewer, load_id, str(SAMPLE), facts.as_snapshot(), [entry[0] for entry in entries])
        ours = [viewer._add_layer_from_data(d, m, k)[0] for d, m, k in entries]
        seen: list = []
        for name in ("inserted", "removed"):
            getattr(viewer.layers.events, name).connect(lambda _e, _n=name: seen.append(_n))

        reverse_in_place(viewer, ours)

        assert seen == [], seen


class TestOnlyTheFirstPosition:
    """The sample has no P axis, so this is where P is actually exercised.

    No multi-position ND2 that may be redistributed exists in the sample set, so
    the split is driven as the pure function it is, on a real numpy array in the
    canonical order that makes a fixed axis offset slice the wrong axis.
    """

    def test_the_split_is_by_axis_name_and_not_by_offset(self) -> None:
        from napari_nd2_loader._core import split_positions_channels

        axes = ["P", "Z", "C", "Y", "X"]
        data = np.arange(3 * 2 * 4 * 5 * 6, dtype=np.uint16).reshape(3, 2, 4, 5, 6)

        by_position, remaining = split_positions_channels(data, axes)

        assert sorted(by_position) == [0, 1, 2]
        assert remaining == ["Z", "Y", "X"]
        for position, channels in by_position.items():
            assert len(channels) == 4
            for channel, array in enumerate(channels):
                np.testing.assert_array_equal(array, data[position, :, channel])

    @needs_sample
    def test_the_reader_takes_the_lowest_position_only(self, monkeypatch) -> None:
        """Every channel of P index 0, and nothing from any other position.

        Driven through the reader's own array step with a three-position array
        standing in for the file, because no multi-position ND2 that may be
        redistributed exists in the sample set.
        """
        import sys
        import types

        from napari_nd2_loader import _reader

        data = np.arange(3 * 2 * 5 * 6, dtype=np.uint16).reshape(3, 2, 5, 6)

        class _Handle:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def to_dask(self, *args, **kwargs):
                return data

        monkeypatch.setattr(_reader, "check_unchanged", lambda *a, **k: None)
        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=lambda _p: _Handle()))
        facts = read_file_facts(str(SAMPLE))._replace(axes=["P", "C", "Y", "X"], path="x.nd2")

        made = _reader._arrays_for_first_position("x.nd2", facts, lazy=True)

        assert len(made) == 2, "both channels, of one position"
        for channel, array in enumerate(made):
            np.testing.assert_array_equal(array, data[0, channel])


@needs_sample
class TestChannelNamesTheFileMayCarry:
    """Names a real acquisition can produce and a test rarely does."""

    def test_duplicate_names_carry_their_source_channel_index(self, tmp_path) -> None:
        """The reader disambiguates, and it is the one that can.

        napari's own LayerList renames a duplicate too, but its suffix is
        assigned in the order the layers were ADDED, so it says where in the list
        a layer landed rather than which channel of the file it came from, and
        loading a different subset gives the same channel a different number.
        """
        patched = _patched_copy(tmp_path, "dupe.nd2", b'value="Jonas_DIC"', b'value="PSM_GFP"  ')
        viewer = ViewerModel()

        viewer.open(str(patched), plugin="napari-nd2-loader")

        names = [layer.name for layer in viewer.layers]
        assert names == ["dupe_PSM_GFP [C0]", "dupe_PSM_GFP [C1]"], names
        assert all("[" not in layer.metadata[METADATA_KEY]["channel_name"] for layer in viewer.layers)
        assert [layer.metadata[METADATA_KEY]["channel_name"] for layer in viewer.layers] == ["PSM_GFP", "PSM_GFP"]

    def test_an_unnamed_channel_is_skipped_by_default(self, tmp_path) -> None:
        """A channel the file did not name is one nobody can ask for by name.

        It is skipped the way a channel called Blank is, and for the same
        reason. The panel lists it and Update loads it.
        """
        patched = _patched_copy(tmp_path, "empty.nd2", b'value="PSM_GFP"', b'value=""       ')
        layers = reader_function(str(patched))

        assert len(layers) == 1
        assert layers[0][1]["metadata"][METADATA_KEY]["channel_index"] == 1, "the one that has a name"

    def test_an_unnamed_channel_still_gets_a_usable_name_when_it_is_loaded(self, tmp_path) -> None:
        """Nothing about skipping it may leave it unnameable once it is asked for.

        Both channels are unnamed here, so the rule has nothing useful to say and
        loads them all, which is the path that has to produce two distinct names.
        """
        patched = _patched_copy(tmp_path, "empty.nd2", b'value="PSM_GFP"', b'value=""       ')
        patched = _patched_copy(tmp_path, "empty2.nd2", b'value="Jonas_DIC"', b'value=""         ', source=patched)
        layers = reader_function(str(patched))

        assert len(layers) == 2
        names = [meta["name"] for _data, meta, _kind in layers]
        assert all(name for name in names), names
        assert not any(name.endswith("_") for name in names), names
        assert len(set(names)) == 2, names

    def test_a_non_ascii_name_survives_intact(self, tmp_path) -> None:
        """The one place a non-ASCII character is the subject rather than a slip.

        A channel named in German, Japanese or anything else is ordinary in a
        real acquisition, and the name has to come back the way it went in.
        """
        patched = _patched_copy(tmp_path, "utf8.nd2", b'value="PSM_GFP"', 'value="Gr\u00fcn_C"'.encode())
        layers = reader_function(str(patched))

        names = [meta["name"] for _data, meta, _kind in layers]
        assert any("Gr\u00fcn_C" in name for name in names), names

    def test_the_pixels_are_untouched_by_the_patch(self, tmp_path) -> None:
        """Or every test above would be about a file nobody can read."""

        patched = _patched_copy(tmp_path, "check.nd2", b'value="PSM_GFP"', b'value="XXXXXXX"')
        with nd2.ND2File(str(SAMPLE)) as handle:
            original = handle.asarray()
        with nd2.ND2File(str(patched)) as handle:
            after = handle.asarray()

        np.testing.assert_array_equal(after, original)


@needs_sample
class TestALazyFailureRaises:
    def test_it_does_not_fall_back_to_an_eager_read(self, monkeypatch) -> None:
        """The reader has nobody to ask, so it refuses rather than deciding.

        Reading the whole file instead is a decision about the caller's memory.
        The assertion that ``asarray`` was never called is the half that matters:
        raising while also having read the file would be worse.
        """
        import sys
        import types

        import nd2 as real_nd2

        import napari_nd2_loader._core as core

        eager_calls: list[int] = []

        class Broken(real_nd2.ND2File):
            def to_dask(self, *args, **kwargs):
                raise RuntimeError("no dask for you")

            def asarray(self, *args, **kwargs):
                eager_calls.append(1)
                return super().asarray(*args, **kwargs)

        proxy = types.SimpleNamespace(ND2File=Broken)
        monkeypatch.setattr(core, "nd2", proxy)
        monkeypatch.setitem(sys.modules, "nd2", proxy)

        with pytest.raises(LazyUnavailableError) as caught:
            reader_function(str(SAMPLE))

        assert "header_test1.nd2" in str(caught.value)
        assert eager_calls == [], "it must not have read the file it refused to read"


class TestDiscoveryThroughNpe2:
    """npe2 resolves the contributions, rather than an import finding the classes.

    An import proves the code is installed. It does not prove napari can find the
    reader or the widget, which is what a manifest is for and what breaks when a
    manifest and a package disagree.
    """

    def _manifest(self):
        from npe2 import PluginManager

        manager = PluginManager.instance()
        manager.discover()
        return manager.get_manifest("napari-nd2-loader")

    def test_the_reader_is_registered_for_both_spellings(self) -> None:
        patterns = {
            pattern for reader in self._manifest().contributions.readers for pattern in reader.filename_patterns
        }
        assert "*.nd2" in patterns
        assert "*.ND2" in patterns

    def test_the_widget_is_registered_under_the_name_the_bridge_asks_for(self) -> None:
        widgets = self._manifest().contributions.widgets
        assert [widget.display_name for widget in widgets] == ["ND2 Loader"]

    def test_both_commands_resolve_to_real_objects(self) -> None:
        """Through npe2's own resolution, so a manifest naming a moved object fails."""
        from npe2.manifest.utils import import_python_name

        for command_id, expected in (
            ("napari-nd2-loader.get_reader", "napari_nd2_loader:get_reader"),
            ("napari-nd2-loader.make_widget", "napari_nd2_loader._widget:ND2DockWidget"),
        ):
            command = next(c for c in self._manifest().contributions.commands if c.id == command_id)
            assert command.python_name == expected
            assert callable(import_python_name(command.python_name))


@needs_sample
class TestThePathOnTheRecord:
    """The file the user named, made absolute, with symlinks left alone."""

    def test_a_relative_path_is_recorded_absolutely(self, tmp_path, monkeypatch) -> None:
        """Or the record stops naming the file the moment anyone changes directory."""
        target = tmp_path / "relative.nd2"
        shutil.copy(SAMPLE, target)
        monkeypatch.chdir(tmp_path)

        layers = reader_function("relative.nd2")

        recorded = layers[0][1]["metadata"][METADATA_KEY]["source_path"]
        assert Path(recorded).is_absolute()
        assert Path(recorded).name == "relative.nd2"

    def test_a_symlink_keeps_the_name_the_user_typed(self, tmp_path) -> None:
        """Someone who opens ``today.nd2`` meant ``today.nd2``.

        Resolving the link would name every layer after its target. The link is
        the name they chose and it is what tells two of their files apart.
        """
        real = tmp_path / "acquisition_2026_08_19_run7.nd2"
        shutil.copy(SAMPLE, real)
        link = tmp_path / "today.nd2"
        try:
            link.symlink_to(real)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks are unavailable in this environment: {exc}")

        layers = reader_function(str(link))

        names = [meta["name"] for _data, meta, _kind in layers]
        assert all(name.startswith("today") for name in names), names
        recorded = layers[0][1]["metadata"][METADATA_KEY]["source_path"]
        assert Path(recorded).name == "today.nd2"


class TestTheEagerReaderReadsOnlyFirstPositionAndWantedChannels:
    """An eager drop must never read positions beyond P=0 or unselected channels."""

    def test_eager_drop_reads_only_p0_frames_once_and_never_calls_asarray(self, monkeypatch) -> None:
        import sys
        import types

        import dask.array as da

        import napari_nd2_loader._core as core
        import napari_nd2_loader._reader as reader_mod
        from napari_nd2_loader._core import Strategy, FileFacts

        # 4 positions x 5 Z-planes x 4 channels (2 blank, 2 fluorescent) x 6 x 8
        truth = np.arange(4 * 5 * 4 * 6 * 8, dtype=np.uint16).reshape(4, 5, 4, 6, 8)
        computed_blocks: list[tuple[int, ...]] = []
        asarray_calls: list[int] = []

        def read_block(block_id=None):
            computed_blocks.append(tuple(block_id))
            p, z = block_id[0], block_id[1]
            if p != 0:
                raise AssertionError(f"reader computed non-zero position block {block_id}")
            return truth[p : p + 1, z : z + 1, :, :, :]

        class MultiPosND2:
            def __init__(self, _path):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def to_dask(self, **kwargs):
                return da.map_blocks(
                    read_block,
                    chunks=((1,) * 4, (1,) * 5, (4,), (6,), (8,)),
                    dtype=np.uint16,
                )

            def asarray(self, *args, **kwargs):
                asarray_calls.append(1)
                raise AssertionError("reader must never call handle.asarray()")

        facts = FileFacts(
            path="/data/multi.nd2",
            sizes={"P": 4, "Z": 5, "C": 4, "Y": 6, "X": 8},
            axes=["P", "Z", "C", "Y", "X"],
            dtype=np.dtype(np.uint16),
            voxel_um={"Z": 0.5, "Y": 0.2, "X": 0.2},
            channel_names=["Black", "mCherry", "Black", "Cy5"],
            position_names=["p0", "p1", "p2", "p3"],
            is_legacy=False,
            is_rgb=False,
            dask_chunk=(1, 1, 4, 6, 8),
            stamp=None,
            channel_emission_nm=(None, 610.0, None, 670.0),
            channel_colors=(None, None, None, None),
        )
        eager_strategy = Strategy("eager", "Eager", 2 * 5 * 6 * 8 * 2, 10**9, 0, 0, 2)

        monkeypatch.setattr(reader_mod, "read_file_facts", lambda _p: facts)
        monkeypatch.setattr(reader_mod, "resolve_strategy", lambda *a, **k: eager_strategy)
        monkeypatch.setattr(reader_mod, "check_unchanged", lambda *a, **k: None)
        monkeypatch.setattr(core, "nd2", types.SimpleNamespace(ND2File=MultiPosND2))
        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=MultiPosND2))

        tuples = reader_function("/data/multi.nd2")

        assert asarray_calls == []
        assert len(tuples) == 2, "only the 2 non-blank channels of P=0"
        # Every P=0 frame read ONCE (5 Z frames total), never twice per channel and never P>0.
        assert computed_blocks == [(0, z, 0, 0, 0) for z in range(5)], computed_blocks
        assert isinstance(tuples[0][0], np.ndarray) and isinstance(tuples[1][0], np.ndarray)
        np.testing.assert_array_equal(tuples[0][0], truth[0, :, 1, :, :])
        np.testing.assert_array_equal(tuples[1][0], truth[0, :, 3, :, :])

    def test_eager_drop_skips_unwanted_channel_chunks_when_c_is_chunked(self, monkeypatch) -> None:
        import sys
        import types

        import dask.array as da

        import napari_nd2_loader._core as core
        import napari_nd2_loader._reader as reader_mod
        from napari_nd2_loader._core import Strategy, FileFacts

        truth = np.arange(2 * 3 * 4 * 4 * 4, dtype=np.uint16).reshape(2, 3, 4, 4, 4)
        computed_blocks: list[tuple[int, ...]] = []

        def read_block(block_id=None):
            computed_blocks.append(tuple(block_id))
            p, z, c = block_id[0], block_id[1], block_id[2]
            if p != 0 or c in {0, 2}:
                raise AssertionError(f"unwanted block {block_id} was computed")
            return truth[p : p + 1, z : z + 1, c : c + 1, :, :]

        class ChannelChunkedND2:
            def __init__(self, _path):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def to_dask(self, **kwargs):
                return da.map_blocks(
                    read_block,
                    chunks=((1, 1), (1, 1, 1), (1, 1, 1, 1), (4,), (4,)),
                    dtype=np.uint16,
                )

        facts = FileFacts(
            path="/data/cchunked.nd2",
            sizes={"P": 2, "Z": 3, "C": 4, "Y": 4, "X": 4},
            axes=["P", "Z", "C", "Y", "X"],
            dtype=np.dtype(np.uint16),
            voxel_um={"Z": 0.5, "Y": 0.2, "X": 0.2},
            channel_names=["Black", "mCherry", "Black", "Cy5"],
            position_names=["p0", "p1"],
            is_legacy=False,
            is_rgb=False,
            dask_chunk=(1, 1, 1, 4, 4),
            stamp=None,
        )
        eager_strategy = Strategy("eager", "Eager", 2 * 3 * 4 * 4 * 2, 10**9, 0, 0, 2)

        monkeypatch.setattr(reader_mod, "read_file_facts", lambda _p: facts)
        monkeypatch.setattr(reader_mod, "resolve_strategy", lambda *a, **k: eager_strategy)
        monkeypatch.setattr(reader_mod, "check_unchanged", lambda *a, **k: None)
        monkeypatch.setattr(core, "nd2", types.SimpleNamespace(ND2File=ChannelChunkedND2))
        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=ChannelChunkedND2))

        tuples = reader_function("/data/cchunked.nd2")

        assert len(tuples) == 2
        assert sorted(computed_blocks) == sorted((0, z, c, 0, 0) for z in range(3) for c in (1, 3))
        np.testing.assert_array_equal(tuples[0][0], truth[0, :, 1, :, :])
        np.testing.assert_array_equal(tuples[1][0], truth[0, :, 3, :, :])

    def test_eager_drop_refuses_with_lazy_unavailable_when_to_dask_fails(self, monkeypatch) -> None:
        """If to_dask cannot open the file, even an eager-sized drop hands over to the panel."""
        import sys
        import types

        import napari_nd2_loader._core as core
        import napari_nd2_loader._reader as reader_mod
        from napari_nd2_loader._core import Strategy, FileFacts

        asarray_calls: list[int] = []

        class BrokenEagerND2:
            def __init__(self, _path):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def to_dask(self, **kwargs):
                raise RuntimeError("dask broken")

            def asarray(self, *args, **kwargs):
                asarray_calls.append(1)
                return np.zeros((2, 3, 2, 4, 4), dtype=np.uint16)

        facts = FileFacts(
            path="/data/broken.nd2",
            sizes={"P": 2, "Z": 3, "C": 2, "Y": 4, "X": 4},
            axes=["P", "Z", "C", "Y", "X"],
            dtype=np.dtype(np.uint16),
            voxel_um={"Z": 0.5, "Y": 0.2, "X": 0.2},
            channel_names=["DAPI", "Cy5"],
            position_names=["p0", "p1"],
            is_legacy=False,
            is_rgb=False,
            dask_chunk=None,
            stamp=None,
        )
        eager_strategy = Strategy("eager", "Eager", 2 * 3 * 4 * 4 * 2, 10**9, 0, 0, 2)

        monkeypatch.setattr(reader_mod, "read_file_facts", lambda _p: facts)
        monkeypatch.setattr(reader_mod, "resolve_strategy", lambda *a, **k: eager_strategy)
        monkeypatch.setattr(reader_mod, "check_unchanged", lambda *a, **k: None)
        monkeypatch.setattr(core, "nd2", types.SimpleNamespace(ND2File=BrokenEagerND2))
        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=BrokenEagerND2))

        with pytest.raises(LazyUnavailableError) as caught:
            reader_function("/data/broken.nd2")

        assert "broken.nd2" in str(caught.value)
        assert asarray_calls == [], "must never fall back to whole-file asarray()"

    def test_eager_drop_handles_non_leading_position_axis(self, monkeypatch) -> None:
        """P does not have to sit at axis 0."""
        import sys
        import types

        import dask.array as da

        import napari_nd2_loader._core as core
        import napari_nd2_loader._reader as reader_mod
        from napari_nd2_loader._core import Strategy, FileFacts

        truth = np.arange(3 * 4 * 2 * 4 * 5, dtype=np.uint16).reshape(3, 4, 2, 4, 5)
        computed_blocks: list[tuple[int, ...]] = []

        def read_block(block_id=None):
            computed_blocks.append(tuple(block_id))
            z, p = block_id[0], block_id[1]
            if p != 0:
                raise AssertionError(f"non-zero P block computed: {block_id}")
            return truth[z : z + 1, p : p + 1, :, :, :]

        class ReorderedND2:
            def __init__(self, _path):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def to_dask(self, **kwargs):
                return da.map_blocks(
                    read_block,
                    chunks=((1, 1, 1), (1, 1, 1, 1), (2,), (4,), (5,)),
                    dtype=np.uint16,
                )

        facts = FileFacts(
            path="/data/reordered.nd2",
            sizes={"Z": 3, "P": 4, "C": 2, "Y": 4, "X": 5},
            axes=["Z", "P", "C", "Y", "X"],
            dtype=np.dtype(np.uint16),
            voxel_um={"Z": 0.5, "Y": 0.2, "X": 0.2},
            channel_names=["DAPI", "Cy5"],
            position_names=["p0", "p1", "p2", "p3"],
            is_legacy=False,
            is_rgb=False,
            dask_chunk=(1, 1, 2, 4, 5),
            stamp=None,
        )
        eager_strategy = Strategy("eager", "Eager", 2 * 3 * 4 * 5 * 2, 10**9, 0, 0, 2)

        monkeypatch.setattr(reader_mod, "read_file_facts", lambda _p: facts)
        monkeypatch.setattr(reader_mod, "resolve_strategy", lambda *a, **k: eager_strategy)
        monkeypatch.setattr(reader_mod, "check_unchanged", lambda *a, **k: None)
        monkeypatch.setattr(core, "nd2", types.SimpleNamespace(ND2File=ReorderedND2))
        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=ReorderedND2))

        tuples = reader_function("/data/reordered.nd2")

        assert len(tuples) == 2
        assert computed_blocks == [(z, 0, 0, 0, 0) for z in range(3)]
        np.testing.assert_array_equal(tuples[0][0], truth[:, 0, 0, :, :])
        np.testing.assert_array_equal(tuples[1][0], truth[:, 0, 1, :, :])

    def test_file_open_failure_raises_oserror_not_lazy_unavailable(self, monkeypatch) -> None:
        """If ND2File(target) itself fails, raise OSError rather than claiming to_dask failed."""
        import sys
        import types

        from napari_nd2_loader import _core as core
        from napari_nd2_loader import _reader as reader_mod
        from napari_nd2_loader._core import Strategy, FileFacts, LazyUnavailableError

        class UnopenableND2:
            def __init__(self, _path):
                raise RuntimeError("corrupt header")

        facts = FileFacts(
            path="/data/broken.nd2",
            sizes={"Z": 2, "C": 1, "Y": 4, "X": 4},
            axes=["Z", "C", "Y", "X"],
            dtype=np.dtype(np.uint16),
            voxel_um={"Z": 0.5, "Y": 0.2, "X": 0.2},
            channel_names=["DAPI"],
            position_names=["pos0"],
            is_legacy=False,
            is_rgb=False,
            dask_chunk=(1, 1, 4, 4),
            stamp=None,
        )
        eager_strategy = Strategy("eager", "Eager", 2 * 4 * 4 * 2, 10**9, 0, 0, 1)

        monkeypatch.setattr(reader_mod, "read_file_facts", lambda _p: facts)
        monkeypatch.setattr(reader_mod, "resolve_strategy", lambda *a, **k: eager_strategy)
        monkeypatch.setattr(reader_mod, "check_unchanged", lambda *a, **k: None)
        monkeypatch.setattr(core, "nd2", types.SimpleNamespace(ND2File=UnopenableND2))
        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=UnopenableND2))

        with pytest.raises(OSError) as exc_info:
            reader_function("/data/broken.nd2")
        assert not isinstance(exc_info.value, LazyUnavailableError)
        assert "corrupt header" in str(exc_info.value)
