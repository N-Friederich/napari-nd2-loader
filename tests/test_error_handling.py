"""What a user is told when the file cannot be read.

These write genuinely broken bytes rather than mocking an exception, because the
exact exception type is part of what makes this hard: nd2 raises ``OSError`` for
unrecognised content, ``FileNotFoundError`` for a missing path, and
``struct.error`` -- which is not an ``OSError`` -- for a truncated header.
"""

from __future__ import annotations

import numpy as np
import pytest

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader._core import stamp_file
from napari_nd2_loader._reader import reader_function
from napari_nd2_loader._widget import ND2ReaderWidget

from ._fakes import FakeViewer, patch_nd2_file


def _broken_files(tmp_path) -> dict[str, str]:
    corrupt = tmp_path / "corrupt.nd2"
    corrupt.write_bytes(b"\x00\x01\x02not an nd2 at all" * 10)

    empty = tmp_path / "empty.nd2"
    empty.write_bytes(b"")

    truncated = tmp_path / "truncated.nd2"
    truncated.write_bytes(b"\xda\xce\xbe\x0a" + b"\x00" * 64)

    return {
        "corrupt": str(corrupt),
        "empty": str(empty),
        "truncated": str(truncated),
        "missing": str(tmp_path / "never_created.nd2"),
    }


@pytest.mark.parametrize("kind", ["corrupt", "empty", "truncated", "missing"])
def test_set_path_reports_the_file_problem_instead_of_raising(qtbot, tmp_path, kind) -> None:
    """Browsing to an unreadable file must not throw out of a Qt slot."""
    path = _broken_files(tmp_path)[kind]
    widget = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    notes: list[str] = []
    widget._notify = notes.append

    widget.set_path(path)  # must not raise

    assert notes, "the user was told nothing"
    assert "could not be read" in notes[0]
    assert kind in notes[0] or "never_created" in notes[0]


@pytest.mark.parametrize("kind", ["corrupt", "truncated", "missing"])
def test_load_reports_the_file_problem_instead_of_raising(qtbot, tmp_path, kind) -> None:
    """A file that becomes unreadable between browsing and loading is handled too."""
    path = _broken_files(tmp_path)[kind]
    widget = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    notes: list[str] = []
    widget._notify = notes.append

    # Pretend metadata was read earlier, so the load path is what fails. The
    # stamp is part of that pretence: set_path stamps every file it accepts, so
    # a widget holding a path it never stamped is a state the UI cannot reach,
    # and the load rightly refuses it.
    widget._path = path
    widget._stamp = stamp_file(path)
    widget._sizes = {"Y": 4, "X": 4}
    widget._axes = ["Y", "X"]
    widget._voxel_um = {"Z": None, "Y": 1.0, "X": 1.0}

    widget._load_into_napari()  # must not raise

    assert notes and "could not be read" in notes[-1]


def test_the_reader_raises_rather_than_reporting_a_no_op(tmp_path) -> None:
    """The reader owns the read: it either returns layers or raises, naming the file.

    Delegating to the dock widget instead would make an unreadable file and a
    missing widget two silent no-ops told apart only by their messages.
    """
    corrupt = tmp_path / "corrupt.nd2"
    corrupt.write_bytes(b"\x00\x01\x02not an nd2 at all" * 10)

    with pytest.raises(OSError, match=r"corrupt\.nd2"):
        reader_function(str(corrupt))


def test_a_missing_file_raises_and_names_itself() -> None:
    with pytest.raises(OSError, match=r"never_created\.nd2"):
        reader_function("/data/never_created.nd2")


def test_load_with_nothing_selected_says_so(qtbot, monkeypatch) -> None:
    """A Load click that produces no layers must not look like nothing happened."""
    from ._fakes import make_nd2_class

    data = np.zeros((2, 8, 6), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("C", "Y", "X"), channel_names=("blank", "Blank")))

    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    notes: list[str] = []
    widget.set_path("/data/sample.nd2")
    widget._set_all_channels(False)  # a file whose channels ALL read blank stays ticked, so untick by hand
    widget._notify = notes.append  # after that, so only the Load click is captured

    assert widget._selected_channels() == []
    widget._load_into_napari()

    assert viewer.layers == []
    assert notes and "channel" in notes[0].lower()


@pytest.mark.parametrize(
    ("exc", "expects_legacy_hint"),
    [
        pytest.param(ModuleNotFoundError("No module named 'imagecodecs'", name="imagecodecs"), True, id="bare"),
        pytest.param(
            ModuleNotFoundError(
                "No module named 'imagecodecs'\n"
                "Reading legacy format nd2 '/data/old.nd2' requires imagecodecs.\n"
                "Please install with `pip install imagecodecs`."
            ),
            True,
            id="wrapped",
        ),
        # The hint must not attach itself to every failure. It keys off the
        # exception, not the file's name, so the same path serves here.
        pytest.param(OSError("not recognized as ND2"), False, id="ordinary"),
    ],
)
def test_legacy_file_error_names_the_extra_to_install(exc, expects_legacy_hint) -> None:
    """nd2 says "pip install imagecodecs". A user of this plugin needs the extra.

    nd2 raises this only when it decodes a frame, and it folds the original
    ModuleNotFoundError text into its own message, so the exception often no
    longer carries ``name``. Both shapes have to be recognised, and an ordinary
    unreadable file must not pick the hint up.
    """
    from napari_nd2_loader._widget import _describe_file_error

    message = _describe_file_error("/data/old.nd2", exc)

    assert "old.nd2" in message
    if expects_legacy_hint:
        assert "napari-nd2-loader[legacy]" in message
        assert "legacy" in message.lower()
    else:
        assert "legacy" not in message.lower()
        assert "not recognized as ND2" in message


@pytest.mark.parametrize(
    ("is_legacy", "decoder_available", "expects_note"),
    [
        pytest.param(True, False, True, id="legacy-without-decoder"),
        # No nagging when imagecodecs is present. The file works.
        pytest.param(True, True, False, id="legacy-with-decoder"),
        # The check keys off the file, not off whether imagecodecs happens to exist.
        pytest.param(False, False, False, id="modern-without-decoder"),
    ],
)
def test_browsing_a_legacy_file_warns_before_load(
    qtbot, monkeypatch, is_legacy, decoder_available, expects_note
) -> None:
    """Say it on browse, not from inside napari's renderer.

    Metadata reads fine without imagecodecs, so a legacy file looks healthy right
    up to the point where a frame is decoded -- which in lazy mode happens during
    rendering, far from anything naming the file. Only that one combination is
    told: a legacy file with the decoder, or a modern file without it, browses in
    silence.
    """
    from ._fakes import make_nd2_class

    data = np.zeros((4, 8, 6), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("Z", "Y", "X"), is_legacy=is_legacy))
    monkeypatch.setattr(widget_module, "imagecodecs_available", lambda: decoder_available)

    widget = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    notes: list[str] = []
    widget._notify = notes.append

    widget.set_path("/data/sample.nd2")

    if expects_note:
        assert notes, "a legacy file with no decoder must say so on browse"
        assert "napari-nd2-loader[legacy]" in notes[0]
    else:
        assert notes == []
    # The metadata itself still has to arrive -- the warning is not a refusal.
    assert widget._sizes == {"Z": 4, "Y": 8, "X": 6}


def _widget_that_cannot_go_lazy(qtbot, monkeypatch, *, viewer=None):
    """A widget on a file whose ``to_dask`` raises, with Lazy selected."""
    from ._fakes import make_nd2_class

    data = np.zeros((4, 8, 6), dtype=np.uint16)
    nd2_class = make_nd2_class(data, ("Z", "Y", "X"))

    def _no_dask(self, wrapper: bool = True, copy: bool = True):
        # Real nd2's signature. A stub that is stricter than the library turns a
        # test of "to_dask raised for its own reason" into a test of the stub.
        raise RuntimeError("this file cannot be memory-mapped")

    nd2_class.to_dask = _no_dask
    patch_nd2_file(monkeypatch, widget_module, nd2_class)

    widget = ND2ReaderWidget(viewer if viewer is not None else FakeViewer())
    qtbot.addWidget(widget)
    widget.set_path("/data/sample.nd2")
    widget._memory_lazy_radio.setChecked(True)
    return widget


@pytest.mark.parametrize(
    ("consents", "layers", "note"),
    [
        # Declining must leave nothing behind, and say so.
        pytest.param(False, 0, "declined", id="decline"),
        # Consent spends the memory, and nothing else needs saying.
        pytest.param(True, 1, None, id="accept"),
    ],
)
def test_a_lazy_request_that_cannot_go_lazy_asks_before_spending_the_memory(
    qtbot, monkeypatch, consents, layers, note
) -> None:
    """The question comes before the allocation, not after it.

    ``asarray`` reads the whole file, every position and channel, and it is the
    step that cannot be taken back once the machine is out of memory. Lazy was
    chosen precisely to avoid holding the file, so reading it anyway and saying
    so afterwards offers a choice that has already been made. Either answer
    leaves the strategy line explaining why the load was eager.
    """
    viewer = FakeViewer()
    widget = _widget_that_cannot_go_lazy(qtbot, monkeypatch, viewer=viewer)

    asked: list[int] = []

    def _answer(whole_file_bytes: int) -> bool:
        asked.append(whole_file_bytes)
        return consents

    widget._confirm_eager_after_lazy_failure = _answer
    notes: list[str] = []
    widget._notify = notes.append
    widget._load_into_napari()

    assert asked, "the user was never asked"
    assert asked[0] == 4 * 8 * 6 * 2, "the figure quoted must be the whole file, not the ticked selection"
    assert len(viewer.layers) == layers
    if note is None:
        assert notes == [], notes
    else:
        assert len(notes) == 1, notes
        assert note in notes[0]
    assert "cannot be opened as a virtual stack" in widget._strategy_label.text()


def test_the_strategy_line_stops_offering_a_lazy_load_that_cannot_happen(qtbot, monkeypatch) -> None:
    """Once ``to_dask`` has raised, there is no lazy mode left to resolve to.

    The memory line, the summary line and the load all read one Strategy, so the
    failure is recorded on it rather than kept beside it. It is a fact about one
    file, so it must not outlive it.
    """
    from ._fakes import make_nd2_class

    widget = _widget_that_cannot_go_lazy(qtbot, monkeypatch)
    widget._confirm_eager_after_lazy_failure = lambda _bytes: False
    widget._notify = lambda _m: None
    widget._load_into_napari()

    strategy = widget.resolve_strategy()
    assert strategy.mode == "eager"
    assert "cannot be memory-mapped" in strategy.lazy_failure
    assert "cannot be opened as a virtual stack" in strategy.reason
    assert "cannot be opened as a virtual stack" in widget._strategy_label.text()

    # Browsing to a file that can be read lazily clears the previous file's failure.
    data = np.zeros((4, 8, 6), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("Z", "Y", "X")))
    widget.set_path("/data/other.nd2")

    assert widget.resolve_strategy().lazy_failure == ""


def test_headless_the_load_raises_a_named_error_rather_than_choosing(qtbot, monkeypatch) -> None:
    """With no dialog to raise there is nobody to ask, so it must not decide.

    A script or the reader's own path gets an exception it can catch instead of a
    silent allocation of the whole file.

    The panel is never shown, which is what a script driving it produces and is
    the real reason this branch is reached. Faking ``QApplication.instance()`` to
    None asserts nothing here, because a QWidget cannot exist without one.
    """
    widget = _widget_that_cannot_go_lazy(qtbot, monkeypatch)
    assert not widget.isVisible(), "a panel nobody showed is a panel nobody can answer"
    widget._notify = lambda _m: None
    # A failure here must FAIL, not hang. Without the guard this reaches a real
    # modal, and this interpreter has no pytest-timeout to bound the wait.
    monkeypatch.setattr(
        widget_module.QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: pytest.fail("a modal nobody can see was raised at a script")),
    )

    with pytest.raises(widget_module.LazyUnavailableError) as raised:
        widget._load_into_napari()

    assert "cannot be memory-mapped" in str(raised.value)
    assert "sample.nd2" in str(raised.value)


def viewer_layers_are_lazy(widget) -> bool:
    """Whether every layer this widget loaded is still a dask graph."""
    import dask.array as da

    layers = list(widget.viewer.layers)
    return bool(layers) and all(isinstance(layer.data, da.Array) for layer in layers)


def test_a_successful_lazy_load_stays_quiet(qtbot, monkeypatch) -> None:
    """No fallback, no message."""
    from ._fakes import make_nd2_class

    data = np.zeros((4, 8, 6), dtype=np.uint16)
    patch_nd2_file(monkeypatch, widget_module, make_nd2_class(data, ("Z", "Y", "X")))

    widget = ND2ReaderWidget(FakeViewer())
    qtbot.addWidget(widget)
    widget.set_path("/data/sample.nd2")
    widget._memory_lazy_radio.setChecked(True)

    notes: list[str] = []
    widget._notify = notes.append
    widget._load_into_napari()

    # Asked as "the load was lazy and said nothing". Asserting only that one
    # fallback sentence is absent stays green with laziness switched off entirely,
    # because that sentence reaches _notify on no path at all.
    assert notes == [], notes
    assert viewer_layers_are_lazy(widget), "a lazy load that quietly went eager is not a quiet lazy load"


def test_a_decode_failure_during_load_is_reported_not_raised(qtbot, monkeypatch) -> None:
    """A per-frame decode failure arrives at compute(), not at open.

    ``to_dask`` builds the array without touching a frame, so a legacy file with
    no imagecodecs opens, reads its metadata and only fails when the eager path
    materialises the array. Measured against a real legacy file,
    aryeh_but3_cont200-1.nd2.
    """
    from ._fakes import make_nd2_class

    data = np.zeros((4, 8, 6), dtype=np.uint16)
    nd2_class = make_nd2_class(data, ("Z", "Y", "X"), is_legacy=True)

    def _exploding_dask(self, wrapper: bool = True, copy: bool = True):
        import dask.array as da_

        arr = da_.from_array(data, chunks=data.shape)

        def _boom(_block):
            raise ModuleNotFoundError(
                "No module named 'imagecodecs'\n"
                "Reading legacy format nd2 'x.nd2' requires imagecodecs.\n"
                "Please install with `pip install imagecodecs`."
            )

        return arr.map_blocks(_boom, dtype=data.dtype)

    nd2_class.to_dask = _exploding_dask
    patch_nd2_file(monkeypatch, widget_module, nd2_class)
    monkeypatch.setattr(widget_module, "imagecodecs_available", lambda: True)

    viewer = FakeViewer()
    widget = ND2ReaderWidget(viewer)
    qtbot.addWidget(widget)
    widget.set_path("/data/old.nd2")
    # Eager, so the array is materialised during Load rather than by the renderer.
    widget._memory_eager_radio.setChecked(True)

    notes: list[str] = []
    widget._notify = notes.append
    widget._load_into_napari()  # must not raise

    assert viewer.layers == [], "nothing may be added when the frames cannot be decoded"
    assert notes, "the failure must be reported"
    assert "napari-nd2-loader[legacy]" in notes[-1]
    assert "old.nd2" in notes[-1]
