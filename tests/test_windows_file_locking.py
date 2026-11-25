"""Whether a live lazy layer locks its source file on Windows.

Open: nd2 reopens the file per chunk, so what happens when the file is renamed or
deleted while a lazy layer still holds the graph is a question only the platform
can answer, and the development machine is macOS. The Windows cell in
.github/workflows/ci.yml already runs this suite, so this is a test rather than a
runner.

It RECORDS the behaviour rather than asserting a guess at it. Both outcomes are
legitimate and the plugin has to cope with whichever one is real:

* the rename and the delete succeed, and a later slice fails when it reopens a
  path that has moved. That is the POSIX behaviour, and napari_nd2_loader reports it as
  a message naming the file rather than as a renderer traceback.
* the rename and the delete are refused with a sharing violation while the lazy
  layer lives. Then a Windows user cannot tidy up their own files until they
  close the layer, and that is a documented limitation rather than a defect this
  plugin can fix, because holding the handle is what makes a lazy layer work.

The assertions are therefore only about the things that are defects under either
behaviour. Which behaviour it is gets printed on a greppable line, so one CI run
settles the question without leaving the Windows cell permanently red.
"""

from __future__ import annotations

import os
import sys
import shutil
from pathlib import Path

import numpy as np
import pytest

from napari_nd2_loader._core import read_file_facts
from napari_nd2_loader._reader import reader_function

SAMPLE = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader" / "header_test1.nd2"

windows_only = pytest.mark.skipif(
    sys.platform != "win32",
    reason="file locking under a live lazy layer is a question only Windows can answer",
)


@pytest.fixture
def live(tmp_path):
    if not SAMPLE.exists():
        pytest.skip("run scripts/download_samples.py for the real ND2 this needs")
    target = tmp_path / "held.nd2"
    shutil.copy(SAMPLE, target)
    return target


def _describe(action) -> str:
    """Run one filesystem action and say what happened, without raising."""
    try:
        action()
    except OSError as exc:
        return f"refused: {type(exc).__name__}: winerror={getattr(exc, 'winerror', None)}: {exc}"
    return "allowed"


def _same_path(candidate: str, target: Path) -> bool:
    """Whether an open-file path from psutil refers to ``target`` on Windows.

    GitHub's Windows runners put ``tmp_path`` under an 8.3 short name
    (``RUNNER~1``) while ``psutil.Process().open_files()`` returns the resolved
    Win32 long path (sometimes prefixed with ``\\\\?\\``), so plain string
    equality misses open handles on the same file.
    """
    cleaned = candidate[4:] if candidate.startswith("\\\\?\\") else candidate
    try:
        if Path(cleaned).samefile(target):
            return True
    except OSError:
        pass
    try:
        return os.path.normcase(str(Path(cleaned).resolve())) == os.path.normcase(str(target.resolve()))
    except OSError:
        return cleaned.lower() == str(target).lower()


def _open_handles(target: Path) -> list[str]:
    """Every open descriptor in this process pointing at ``target``."""
    import psutil

    try:
        return [f.path for f in psutil.Process().open_files() if _same_path(f.path, target)]
    except psutil.Error:  # pragma: no cover - platform refusal, not a result
        return []


@windows_only
def test_the_handle_measurement_can_see_a_handle(live) -> None:
    """The positive control, first. A run of zeros must not be a run of blindness.

    Every assertion below is "no handle is open". Without this, a psutil that
    reports nothing on Windows would make all of them pass and prove nothing,
    which is the exact failure this suite exists to avoid.
    """
    import nd2

    assert _open_handles(live) == [], "nothing is open before the control"
    with nd2.ND2File(str(live)):
        assert _open_handles(live), "psutil cannot see an open ND2 on this platform"
    assert _open_handles(live) == [], "and the handle goes when the file is closed"


#: Grep the Windows CI log for this. One run settles the question.
MARKER = "LAZY LAYER FILE LOCK"


@windows_only
@pytest.mark.parametrize("what", ["rename", "delete"])
def test_record_what_windows_does_to_a_held_file(live, tmp_path, capsys, what) -> None:
    """Record it, and assert only what must be true whichever way it goes.

    Deliberately not a failing tripwire. A test that fails on both outcomes turns
    the Windows cell permanently red to deliver one sentence, and a red cell that
    is expected to be red stops being read. This prints a greppable line instead
    and asserts the two things that are defects under either behaviour: the
    plugin must not crash, and a slice after the file has moved must fail with
    something that names the file rather than with a bare renderer traceback.
    """
    layers = reader_function(str(live))
    held = layers[0][0]
    assert np.asarray(held[0, 0]).size, "the layer is live before anything is moved"

    # A leak fails HERE, whatever Windows then decides about the rename. An idle
    # lazy layer holds no handle: nd2 reopens the file per chunk and closes it
    # again, measured at zero between computes. So a handle open while nothing is
    # computing is a leak, and without this assertion a leak would be recorded as
    # "Windows refused the rename" and read as a platform fact.
    idle = _open_handles(live)
    assert idle == [], f"an idle lazy layer is holding {len(idle)} handle(s) on the source: {idle}"

    action = (lambda: live.rename(tmp_path / "moved.nd2")) if what == "rename" else live.unlink
    outcome = _describe(action)

    slice_after = "not attempted"
    if outcome == "allowed":
        slice_after = _describe(lambda: np.asarray(held[1, 0]))
        if slice_after != "allowed":
            assert "held.nd2" in slice_after or "moved.nd2" in slice_after, (
                f"a slice of a file that moved must name the file: {slice_after}"
            )

    with capsys.disabled():
        print(f"\n{MARKER}: {what} of a file under a live lazy layer -> {outcome}")
        print(f"{MARKER}: a slice afterwards -> {slice_after}")


@windows_only
def test_the_reader_itself_leaves_no_handle(live) -> None:
    """The half that is already known, and should hold on Windows too.

    The reader opens the file, describes it, and closes it. If a rename is
    refused even after a metadata read, with no lazy graph anywhere, then the
    leak is ours rather than an unavoidable consequence of laziness. This one is
    a real assertion, because there is only one acceptable answer.
    """
    facts = read_file_facts(str(live))
    assert facts.sizes

    held = _open_handles(live)
    assert held == [], f"reading metadata left {len(held)} handle(s) open: {held}"

    outcome = _describe(lambda: live.rename(live.with_name("renamed.nd2")))

    assert outcome == "allowed", (
        f"reading metadata alone left a handle open on Windows: {outcome}. "
        "That is a defect in this plugin rather than a fact about lazy loading."
    )


@windows_only
def test_a_finished_compute_leaves_no_handle(live) -> None:
    """The other place a leak would hide, and it is a real assertion too.

    nd2 reopens the file to read a chunk. If it does not close it again, every
    slice a user scrubs past leaves a handle behind, and on Windows that is what
    turns "cannot delete my own file" into a permanent state rather than a
    momentary one.
    """
    layers = reader_function(str(live))
    held = layers[0][0]
    np.asarray(held[0, 0])
    np.asarray(held[1, 0])

    open_now = _open_handles(live)

    assert open_now == [], f"{len(open_now)} handle(s) survived the computes: {open_now}"
