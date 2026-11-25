"""A file replaced at the same path is refused, rather than read under old metadata.

The hazard is not a corrupt file. It is a plausible one: metadata is read from
file A, file A is replaced at the same path by file B of the same shape, and the
lazy graph or the eager read then pairs A's description with B's pixels. Nothing
raises, nothing looks wrong, and the picture is of the wrong acquisition.

What is checked is the filesystem's own description of the file: device, inode,
length and modification time, captured before the metadata read and compared
again at every later acquisition. That is practical change detection and not
proof that the bytes are unchanged, and the last test here pins exactly which
case it does not see.
"""

from __future__ import annotations

import os
import sys
import shutil
from pathlib import Path

import dask
import numpy as np
import pytest

from napari_nd2_loader import SourceChangedError
from napari_nd2_loader._core import stamp_file, check_unchanged, read_file_facts
from napari_nd2_loader._reader import _arrays_for_first_position
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer

SAMPLE = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader" / "header_test1.nd2"

needs_sample = pytest.mark.skipif(
    not SAMPLE.exists(),
    reason="run scripts/download_samples.py for the real ND2 these need",
)


@pytest.fixture
def live(tmp_path):
    """One real ND2 at a path a test is free to replace under it."""
    if not SAMPLE.exists():
        pytest.skip("needs the real sample")
    target = tmp_path / "acquisition.nd2"
    shutil.copy(SAMPLE, target)
    return target


def _replace(target: Path) -> None:
    """Put a different copy of the same content at the same path.

    Deliberately the same content. A replacement that changed the pixels would be
    caught by any check at all. The one that matters is the re-run of the same
    acquisition to the same name, which differs only in the filesystem's own
    record of it.
    """
    spare = target.with_name("spare.nd2")
    shutil.copy(SAMPLE, spare)
    spare.replace(target)


#: Windows refuses to rename or replace a file another handle holds open
#: (WinError 5, access denied), so a swap while nd2 has the file open cannot be
#: staged there at all. The checks run everywhere. It is the swap that the OS
#: forbids.
posix_only_swap = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows refuses to replace a file that is held open, so the swap cannot be staged",
)


class TestTheStampItself:
    @needs_sample
    def test_it_reports_all_four_fields(self, live) -> None:
        """All four, because each catches something the others do not."""
        stamp = stamp_file(str(live))
        info = live.stat()

        assert stamp is not None
        assert stamp.dev == info.st_dev
        assert stamp.ino == info.st_ino
        assert stamp.size == info.st_size
        assert stamp.mtime_ns == info.st_mtime_ns

    @needs_sample
    def test_a_touch_alone_is_a_mismatch(self, live) -> None:
        """mtime_ns is the only field that catches an in-place rewrite.

        Same inode, same length, different contents is exactly what rewriting a
        file in place looks like, and nothing else in the stamp sees it. Without
        this the field could be dropped and no test would notice.
        """
        baseline = stamp_file(str(live))
        info = live.stat()
        os.utime(live, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))

        assert stamp_file(str(live)).ino == baseline.ino, "the inode is deliberately unchanged"
        assert stamp_file(str(live)).size == baseline.size
        with pytest.raises(SourceChangedError):
            check_unchanged(str(live), baseline, when="a test")

    def test_two_unknowns_are_not_a_mismatch(self, tmp_path) -> None:
        """A path stat never described stamps as None, and two Nones are not a mismatch.

        None is "unknown", never "unchanged". Refusing here would cost a readable
        file to protect against nothing, and this is the one case the check
        openly does not cover.
        """
        missing = str(tmp_path / "never_created.nd2")
        assert stamp_file(missing) is None, "a path the filesystem will not describe stamps as unknown"
        check_unchanged(missing, None, when="a test")

    @needs_sample
    def test_a_file_that_appears_under_an_unknown_baseline_is_a_mismatch(self, tmp_path) -> None:
        """One unknown against one known is a mismatch, and the message says what the caller did."""
        target = tmp_path / "late.nd2"
        baseline = stamp_file(str(target))
        assert baseline is None
        shutil.copy(SAMPLE, target)
        with pytest.raises(SourceChangedError) as caught:
            check_unchanged(str(target), baseline, when="a test", consequence="the pixels were discarded")
        message = str(caught.value)
        assert "late.nd2" in message
        assert "the pixels were discarded" in message
        assert "nothing was loaded" not in message

    @needs_sample
    def test_a_file_that_vanishes_is_a_mismatch(self, live) -> None:
        """The other direction, and the branch that has to carry ``consequence`` too.

        A hardcoded "nothing was loaded" here tells a user whose layer is already
        on screen the one thing that is not true, so its absence is asserted.
        """
        baseline = stamp_file(str(live))
        live.unlink()
        with pytest.raises(SourceChangedError) as caught:
            check_unchanged(str(live), baseline, when="a test", consequence="the pixels were discarded")
        message = str(caught.value)
        assert "the pixels were discarded" in message
        assert "nothing was loaded" not in message


class TestTheReaderRefusesAReplacedFile:
    @needs_sample
    @posix_only_swap
    def test_a_replacement_during_the_metadata_read_is_caught(self, live, monkeypatch) -> None:
        """The file can be swapped while it is being described, so both ends are stamped.

        A single stamp taken before the open would describe a file that was
        already gone by the time the description finished.
        """
        import napari_nd2_loader._core as core

        real = core.nd2.ND2File

        class SwappingND2File(real):
            def __exit__(self, *args):
                _replace(live)
                return super().__exit__(*args)

        monkeypatch.setattr(core.nd2, "ND2File", SwappingND2File)
        with pytest.raises(SourceChangedError):
            read_file_facts(str(live))

    @needs_sample
    @pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
    def test_a_swap_while_the_file_is_open_is_caught_on_both_paths(self, live, monkeypatch, lazy) -> None:
        """The check on the far side of the open, on both branches.

        Checking only before the open says nothing about the file that was
        actually read. The lazy branch is the default for anything with a time
        axis or over half free memory, so it needs that check as much as the
        eager branch that materialises pixels.
        """
        import sys
        import types

        import nd2 as real_nd2

        facts = read_file_facts(str(live))

        class SwappingND2File(real_nd2.ND2File):
            """Replaces the file at the moment the reader lets go of it."""

            def __exit__(self, *args):
                out = super().__exit__(*args)
                _replace(live)
                return out

        monkeypatch.setitem(sys.modules, "nd2", types.SimpleNamespace(ND2File=SwappingND2File))

        with pytest.raises(SourceChangedError):
            _arrays_for_first_position(str(live), facts, lazy=lazy)

    @needs_sample
    def test_an_untouched_file_reads_normally(self, live) -> None:
        facts = read_file_facts(str(live))
        arrays = _arrays_for_first_position(str(live), facts, lazy=True)
        assert len(arrays) == int(facts.sizes["C"])


class TestTheWidgetRefusesAReplacedFile:
    @needs_sample
    def test_load_after_a_replacement_adds_nothing_and_names_the_file(self, qtbot, live) -> None:
        widget = ND2ReaderWidget(FakeViewer())
        qtbot.addWidget(widget)
        widget.set_path(str(live))
        assert widget._sizes, "the metadata read is the precondition for this test"
        notes: list[str] = []
        widget._notify = notes.append

        _replace(live)
        widget._load_into_napari()

        assert not list(widget.viewer.layers)
        assert notes and "acquisition.nd2" in notes[-1]
        assert "changed on disk" in notes[-1]

    @needs_sample
    def test_browsing_again_accepts_the_new_file(self, qtbot, live) -> None:
        """The refusal is not a dead end. Reading the file again is the way out."""
        widget = ND2ReaderWidget(FakeViewer())
        qtbot.addWidget(widget)
        widget.set_path(str(live))
        _replace(live)

        widget.set_path(str(live))
        assert widget._sizes
        assert widget._stamp == stamp_file(str(live))


class TestWhatItCannotSee:
    @needs_sample
    def test_a_rewrite_that_keeps_all_four_fields_is_not_detected(self, live) -> None:
        """The documented limit, pinned so the claim in the docstring stays true.

        Rewriting the bytes in place, then restoring the length and the
        modification time, leaves the inode alone as well. Nothing cheap sees
        that, and the docstring says so rather than claiming the bytes are proven
        unchanged.
        """
        baseline = stamp_file(str(live))
        before = live.stat()
        with live.open("r+b") as handle:
            handle.seek(0)
            head = handle.read(16)
            handle.seek(0)
            handle.write(bytes(len(head)))
        os.utime(live, ns=(before.st_atime_ns, before.st_mtime_ns))

        assert live.stat().st_size == before.st_size
        check_unchanged(str(live), baseline, when="a test")

        # Put the file back, so nothing else in this session reads the damage.
        with live.open("r+b") as handle:
            handle.seek(0)
            handle.write(head)
        os.utime(live, ns=(before.st_atime_ns, before.st_mtime_ns))


class TestTheExceptionIsAPublicContract:
    """`SourceChangedError` is exported, so what it does is a release commitment.

    A user catches it, logs it, and in a multiprocessing or a Qt-worker setting
    hands it across a process boundary. Each of those is a way it can let someone
    down that a plain "it raises" test would not notice.
    """

    def test_it_is_importable_from_the_package_root(self) -> None:
        """Exported, and an OSError, so a caller who already handles unreadable files handles this too."""
        import napari_nd2_loader

        assert "SourceChangedError" in napari_nd2_loader.__all__
        from napari_nd2_loader import SourceChangedError as exported

        assert exported is SourceChangedError
        assert issubclass(SourceChangedError, OSError)

    def test_it_is_documented(self) -> None:
        """It is public, so its docstring is the only thing telling anyone what it means."""
        doc = SourceChangedError.__doc__ or ""
        assert len(doc.split()) > 20, doc

    def test_it_survives_a_round_trip_through_pickle(self) -> None:
        """A worker process raising it must not turn into a different exception.

        Custom exception classes break this the moment they take arguments their
        __init__ reorders, and it fails only in the setting nobody tests in.
        """
        import pickle

        original = SourceChangedError("'x.nd2' changed on disk")
        restored = pickle.loads(pickle.dumps(original))

        assert type(restored) is SourceChangedError
        assert str(restored) == str(original)

    @needs_sample
    def test_its_message_names_the_file_and_not_the_path(self, live) -> None:
        """A message reaches a notification, a log and a bug report.

        The reader absolutises every path it is given, so interpolating one whole
        would put the user's directory layout into all three. And it says what
        the caller did about the change, so a slice never claims a load.
        """
        baseline = stamp_file(str(live))
        _replace(live)

        with pytest.raises(SourceChangedError) as caught:
            check_unchanged(str(live), baseline, when="a test", consequence="the pixels were discarded")

        message = str(caught.value)
        assert "acquisition.nd2" in message
        assert str(live.parent) not in message, message
        assert "the pixels were discarded" in message
        assert "nothing was loaded" not in message

    def test_no_message_this_package_raises_carries_a_directory(self) -> None:
        """The same rule over EVERY module, checked on the parsed source.

        Grepping literal strings covers only the modules and spellings it names.
        Deciding by a whitelist of NAMES both misses and over-fires: a real
        directory leak written as ``{Path(self._path).parent}`` or through a
        local alias passes, while a local called ``target`` holding the string
        "physical um" is reported as a path.

        This decides by what the expression IS. ``_path_leaks`` follows path
        values through local assignments and flags interpolating one whole. Its
        own tests are below.
        """
        import pathlib as _pathlib

        import napari_nd2_loader

        # The package as imported, so this walks the copy under test and finds it
        # at all when the suite runs from a wheel outside the checkout.
        package = _pathlib.Path(napari_nd2_loader.__file__).resolve().parent
        sources = sorted(package.glob("*.py"))
        assert sources, f"no package sources found under {package}, so this scan would prove nothing"
        offenders = []
        for path in sources:
            offenders.extend(f"{path.name}:{line} interpolates {what}" for line, what in _path_leaks(path.read_text()))
        assert offenders == [], "these would put a directory into a user-facing string:\n  " + "\n  ".join(offenders)


class TestTheScannerItself:
    """The scanner is code, so it is driven like code.

    Each case is a form a whitelist of names gets wrong in one direction or the
    other.
    """

    @pytest.mark.parametrize(
        "line",
        [
            'self._notify(f"{self._path} is gone")',
            'target = absolute_path(given)\nraise OSError(f"{target} is gone")',
            'raise OSError(f"{facts.path} is gone")',
            "raise OSError(f\"{record['source_path']} is gone\")",
            # The forms a whitelist of names misses.
            'folder = Path(self._path).parent\nself._notify(f"{folder} is gone")',
            'whole = str(self._path)\nself._notify(f"{whole} is gone")',
            'self._notify(f"{Path(self._path).parent} is gone")',
            'self._notify(f"{str(self._path)} is gone")',
            'here = self._path\nthere = here\nself._notify(f"{there} is gone")',
            'self._notify(f"{Path(self._path).parents[1]} is gone")',
            # The exemptions are one call each: a diagnostic log is _suppressed
            # only, and on-screen text is setToolTip only.
            'self._notify(f"read {self._path}")',
            'button.setText(f"{entry.path}")',
        ],
    )
    def test_it_catches_a_bare_path(self, line) -> None:
        assert _path_leaks(line), line

    @pytest.mark.parametrize(
        "line",
        [
            'self._notify(f"{Path(self._path).name} is gone")',
            'self._notify(f"{Path(facts.path).stem} is gone")',
            'mode_name = "physical um"\nself._notify(f"loaded in {mode_name}")',
            'target = "physical um"\nself._notify(f"loaded in {target}")',
            'count = len(layers)\nself._notify(f"{count} layers")',
            # _suppressed writes to a logger, not to a user.
            '_suppressed(f"read {self._path}", exc)',
            # A tooltip is on the user's own screen and travels nowhere, and the
            # file list needs it: two acquisitions called sample.nd2 in different
            # folders are one row each, and the name alone cannot tell them apart.
            # Joined to something else with +, it is still a tooltip.
            'button.setToolTip(f"{entry.path}")',
            'button.setToolTip(f"{entry.path}" + tail)',
        ],
    )
    def test_it_does_not_fire_on_what_is_not_a_path(self, line) -> None:
        """The last three hold a path, but not one the rule is about.

        It goes to a log or stays on the user's own screen.
        """
        assert _path_leaks(line) == [], line


@needs_sample
class TestTruncationUnderALiveLazyLayer:
    """nd2 fabricates zeros for a frame it cannot reach, and says nothing.

    ``modern_reader.py`` builds a numpy array over the memory map at the frame's
    recorded offset. When the file has shrunk under it that raises TypeError,
    which is caught and answered with ``np.zeros`` of the right shape. Closing the
    file drops the map and keeps the chunkmap, so the offsets outlive the bytes
    they point at.

    The result is a black image rather than an error, through every compute path
    there is, which is plausible wrong science and worse than a crash. The guard
    is per block because that is where the fabrication happens, and it costs one
    stat against a chunk read of megabytes.
    """

    def _live_layer(self, live):
        """A lazy array over ``live``, proven to work before anything is broken."""
        arrays = _arrays_for_first_position(str(live), read_file_facts(str(live)), lazy=True)
        assert int(np.asarray(arrays[0][0, 0]).sum()) > 0, "the control read must return real pixels"
        return arrays[0]

    @staticmethod
    def _truncate(live) -> None:
        with live.open("r+b") as handle:
            handle.truncate(100_000)

    @pytest.mark.parametrize(
        ("label", "compute"),
        [
            ("np.asarray", lambda arr: np.asarray(arr[0, 0])),
            ("indexed compute", lambda arr: arr[0, 0].compute()),
            ("dask.compute", lambda arr: dask.compute(arr[0, 0])[0]),
            ("whole array", np.asarray),
        ],
    )
    def test_every_compute_path_refuses_rather_than_returning_zeros(self, live, label, compute) -> None:
        """And the message does not claim a load, which is the case ``consequence`` was added for."""
        arr = self._live_layer(live)
        self._truncate(live)

        with pytest.raises(SourceChangedError) as caught:
            compute(arr)

        message = str(caught.value)
        assert "acquisition.nd2" in message
        assert "discarded rather than displayed" in message, message
        assert "nothing was loaded" not in message, message

    def test_napari_own_slicing_refuses_too(self, live) -> None:
        """The path that matters, because it is the one a user is on.

        A layer already in the viewer, re-sliced after the file shrank. Without
        the guard the canvas shows a black frame and nothing anywhere says why.
        """
        from napari.components import ViewerModel

        from napari_nd2_loader._reader import reader_function

        layers = reader_function(str(live))
        viewer = ViewerModel()
        layer = viewer.add_image(layers[0][0], **layers[0][1])
        assert int(np.asarray(layer._slice.image.raw).sum()) > 0

        self._truncate(live)

        with pytest.raises(SourceChangedError):
            viewer.dims.current_step = (1, 0, 0, 0)
            np.asarray(layer._slice.image.raw)

    def test_an_intact_file_computes_every_block_without_complaint(self, live) -> None:
        """The guard runs on all 21 blocks, so a false positive would be constant."""
        arr = self._live_layer(live)

        whole = np.asarray(arr)

        assert whole.any()
        assert whole.shape == arr.shape

    def test_the_handles_are_closed_after_the_refusal(self, live) -> None:
        """A guard that raises must not leave the file open behind it."""
        import psutil

        arr = self._live_layer(live)
        self._truncate(live)

        with pytest.raises(SourceChangedError):
            np.asarray(arr[0, 0])

        def _matches(candidate: str) -> bool:
            cleaned = candidate[4:] if candidate.startswith("\\\\?\\") else candidate
            try:
                if Path(cleaned).samefile(live):
                    return True
            except OSError:
                pass
            try:
                return os.path.normcase(str(Path(cleaned).resolve())) == os.path.normcase(str(live.resolve()))
            except OSError:
                return cleaned.lower() == str(live).lower()

        still_open = [f.path for f in psutil.Process().open_files() if _matches(f.path)]
        assert still_open == [], still_open

    def test_an_unstamped_path_is_not_wrapped(self) -> None:
        """No baseline means no question to ask, and no syscall per block to ask it.

        An eager array is passed through for the other reason: it has no blocks,
        and the check before it materialised already ran.
        """
        import dask.array as da

        from napari_nd2_loader._core import guard_blocks

        lazy = da.zeros((4, 4), chunks=(2, 2))
        eager = np.zeros((4, 4))

        assert guard_blocks(lazy, "/nowhere.nd2", None) is lazy
        assert guard_blocks(eager, "/nowhere.nd2", stamp_file(__file__)) is eager


def _truncate_and_pad_back(live: Path, size: int) -> None:
    """Cut the file short, then pad it back out to ``size`` with zeros."""
    with live.open("r+b") as handle:
        handle.truncate(100_000)
    with live.open("r+b") as handle:
        handle.seek(0, 2)
        handle.write(bytes(size - 100_000))


def _overwrite_frames_in_place(live: Path, size: int) -> None:
    """Rewrite bytes in the middle of the file without changing its length."""
    with live.open("r+b") as handle:
        handle.seek(size // 2)
        handle.write(b"\xff" * 4096)


@needs_sample
class TestWhatTheBlockGuardStillCannotSee:
    """Pinned, so the docstring cannot quietly start claiming more than it does."""

    @pytest.mark.parametrize(
        ("label", "damage"),
        [
            ("truncated and padded back", _truncate_and_pad_back),
            ("frames overwritten in place", _overwrite_frames_in_place),
        ],
    )
    def test_a_truncation_padded_back_with_its_mtime_restored(self, live, label, damage) -> None:
        """The first of these returns PARTIAL data rather than zeros.

        Worse than the case that is caught, and no cheap check sees either: same
        size, same mtime, nothing observable moved.
        """
        facts = read_file_facts(str(live))
        arrays = _arrays_for_first_position(str(live), facts, lazy=True)
        before = live.stat()

        damage(live, before.st_size)
        os.utime(live, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert stamp_file(str(live)) == facts.stamp, "the stamp is deliberately identical again"

        np.asarray(arrays[0][0, 0])  # must not raise: there is nothing to see


def test_the_default_consequence_still_reads_as_a_load() -> None:
    """Most callers ARE a load, and the default must not become jargon.

    At module level rather than inside a class: it needs no file and reads one
    signature, so gating it on the real sample would skip it on a machine that
    has none, and a skip count reads as coverage that is merely absent.
    """
    import inspect

    from napari_nd2_loader._core import check_unchanged as checked

    assert inspect.signature(checked).parameters["consequence"].default == "nothing was loaded"


@needs_sample
class TestTheChecksThatFireBeforeAnythingIsSpent:
    """Two of the reader's three change checks are not about the error at all.

    Deleting either leaves the module green, because the check after the close
    catches the same replaced file and raises the same error. What it does not do
    is stop the work: without the check before the open, the file is opened and
    read first, and without the check immediately before ``asarray`` the WHOLE
    file goes into memory and is then thrown away.

    So these do not assert that an error is raised. They assert that the step
    which costs something never happens, which is the only thing the two extra
    checks are there for.
    """

    @pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
    def test_a_stale_stamp_means_the_file_is_never_opened(self, live, monkeypatch, lazy) -> None:
        """The gap the reader itself has: describe, then acquire again.

        The check before the open runs before the lazy/eager branch, so both are
        refused here, and the message names the file.
        """
        import nd2

        facts = read_file_facts(str(live))
        _replace(live)
        opens = []
        real = nd2.ND2File

        def spy(*args, **kwargs):
            opens.append(args[0] if args else None)
            return real(*args, **kwargs)

        monkeypatch.setattr(nd2, "ND2File", spy)

        with pytest.raises(SourceChangedError) as caught:
            _arrays_for_first_position(str(live), facts, lazy=lazy)

        assert "acquisition.nd2" in str(caught.value)
        assert opens == [], "the file was opened although the stamp was already stale"

    @posix_only_swap
    def test_a_file_replaced_while_open_is_never_read_into_memory(self, live, monkeypatch) -> None:
        """The step the docstring calls the one that cannot be taken back."""
        import nd2

        facts = read_file_facts(str(live))
        reads = []
        real = nd2.ND2File

        class Swapping(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                # Replaced after the open and before anything is asked of it,
                # which is the window the third check exists for.
                _replace(live)

            def asarray(self, *args, **kwargs):
                reads.append("asarray")
                return super().asarray(*args, **kwargs)

            def to_dask(self, *args, **kwargs):
                reads.append("to_dask")
                return super().to_dask(*args, **kwargs)

            def read_frame(self, *args, **kwargs):
                reads.append("read_frame")
                return super().read_frame(*args, **kwargs)

        monkeypatch.setattr(nd2, "ND2File", Swapping)

        with pytest.raises(SourceChangedError):
            _arrays_for_first_position(str(live), facts, lazy=False)

        assert reads == [], "pixels or graphs were read for a file that had already changed"


#: Calls whose f-strings go to a logger rather than to a user. A path there is
#: diagnostic, and for the one case that matters, a path that would not resolve,
#: its basename would be meaningless.
_DIAGNOSTIC = {"_suppressed", "debug", "info", "warning", "error", "exception"}

#: A tooltip is on the user's own screen and goes nowhere else. It does not reach
#: a notification, a log or a bug report, which is what the rule below is about,
#: and the file list needs the whole path in one: two acquisitions named
#: sample.nd2 in different folders are one row each and the name alone cannot
#: tell them apart. Deliberately narrow, and it is one call, not a category.
_ON_SCREEN_ONLY = {"setToolTip"}

#: Attributes and subscripts that hold a whole path in this package.
_PATH_ATTRS = {"path", "_path", "source_path"}
#: Calls that return a path when given one, or make one out of a string.
_PATH_CALLS = {"Path", "absolute_path", "fspath", "str", "abspath", "expanduser", "resolve"}
#: The two sanctioned ways to name a file in a message.
_SANCTIONED = {"name", "stem"}


def _path_leaks(source: str) -> list[tuple[int, str]]:
    """Every f-string in ``source`` that interpolates a whole path.

    Decides by what the expression is rather than by what it is called, and
    follows a path through plain local assignments, because ``folder =
    Path(self._path).parent`` and ``{folder}`` are one leak written on two lines.

    Deliberately conservative in one direction only: a name is a path when
    something visibly made it one. A local called ``target`` holding "physical
    um" is not a path, and reporting it as one would force a rename on a variable
    that is not wrong.

    Returns:
        ``(line number, what was interpolated)`` for each finding.
    """
    import ast

    tree = ast.parse(source)
    tainted: set[str] = set()

    def is_path(node) -> bool:
        if isinstance(node, ast.Attribute):
            if node.attr in _SANCTIONED:
                return False
            if node.attr in _PATH_ATTRS:
                return True
            # .parent and .parents are still the directory this exists to keep out.
            return node.attr in {"parent", "parents"} and is_path(node.value)
        if isinstance(node, ast.Name):
            return node.id in tainted
        if isinstance(node, ast.Call):
            func = node.func
            named = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if named in _SANCTIONED:
                return False
            if named in _PATH_CALLS:
                return any(is_path(arg) for arg in node.args) or named in {"Path", "absolute_path"}
            return False
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and node.slice.value in _PATH_ATTRS:
                return True
            return is_path(node.value)
        return False

    # Two passes, so `here = self._path` then `there = here` is followed. A third
    # would buy nothing: nothing in this package chains an alias further.
    for _ in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and is_path(node.value):
                tainted.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
                and is_path(node.value)
            ):
                tainted.add(node.target.id)

    # Walked rather than matched directly on the argument: an f-string joined to
    # something else with + is still an argument of that call, and reading only
    # the top-level node misses it.
    exempt = _DIAGNOSTIC | _ON_SCREEN_ONLY
    diagnostic = {
        id(part)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")) in exempt
        for argument in node.args
        for inner in ast.walk(argument)
        if isinstance(inner, ast.JoinedStr)
        for part in inner.values
    }

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FormattedValue) or id(node) in diagnostic:
            continue
        if is_path(node.value):
            found.append((node.lineno, ast.unparse(node.value)))
    return found


@needs_sample
class TestTheMessageDescribesWhatActuallyHappened:
    """`consequence` exists so a slice does not claim a load, and it must reach
    every branch that raises. Each branch is pinned by the test that raises
    through it. What is pinned here is the one case the guard leaves to nd2,
    whose own error already says what happened."""

    def test_a_deleted_file_is_nd2s_error_and_not_ours(self, live) -> None:
        """It is easy to assume the guard covers this too.

        A file that is gone raises FileNotFoundError from nd2 when it reopens the
        path, before the guard runs, because the guard checks the block AFTER it
        is produced. That is a loud error naming the path, which is the outcome
        wanted, so nothing is added. What the guard exists for is the case nd2
        answers quietly, which is truncation.
        """
        facts = read_file_facts(str(live))
        arrays = _arrays_for_first_position(str(live), facts, lazy=True)
        np.asarray(arrays[0][0, 0])
        live.unlink()

        with pytest.raises(FileNotFoundError) as caught:
            np.asarray(arrays[0][1, 0])

        assert "acquisition.nd2" in str(caught.value)
