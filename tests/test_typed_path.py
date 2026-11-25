"""The path field is read back, and a bad path changes nothing.

An editable field nobody reads back is a silent wrong-file load: type one path,
press Load, and the stored file loads under the stored file's name with nothing
on screen saying so.

The field has a button beside it and Enter does the same thing. Because the field
is editable, "nothing changes on failure" cannot mean the panel looks untouched:
the text someone typed is theirs and stays visible. What it means is that the
draft and the accepted path are separate things. ``_path`` is written only once a
file has been read, so a refusal leaves the preview, the tick lists, the
registry, the layers already in the viewer and the path a later Load would use
exactly as they were.
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel

import napari_nd2_loader._widget as widget_module
from napari_nd2_loader._widget import ND2ReaderWidget
from napari_nd2_loader._registry import registry

from ._fakes import make_nd2_class, patch_nd2_file


@pytest.fixture
def widget(qtbot, monkeypatch):
    patch_nd2_file(
        monkeypatch,
        widget_module,
        make_nd2_class(np.zeros((2, 4, 8, 6), np.uint16), ("C", "Z", "Y", "X"), channel_names=("GFP", "DAPI")),
    )
    panel = ND2ReaderWidget(ViewerModel())
    qtbot.addWidget(panel)
    panel._memory_eager_radio.setChecked(True)
    return panel


@pytest.fixture
def nd2_files(tmp_path):
    """Real files on disk. Their bytes are never read: the ND2 reader is faked.

    They have to exist all the same, because the path is validated and stamped
    before anything opens it, and both of those ask the filesystem.
    """
    first, second = tmp_path / "first.nd2", tmp_path / "second.nd2"
    for path in (first, second):
        path.write_bytes(b"")
    return first, second


class TestOpeningWhatWasTyped:
    @pytest.mark.parametrize(
        "trigger",
        [
            pytest.param(lambda w: w._open_typed_path(), id="button"),
            pytest.param(lambda w: w._file_edit.returnPressed.emit(), id="enter"),
        ],
    )
    def test_the_button_reads_the_field(self, widget, nd2_files, trigger) -> None:
        """Enter in the field is wired to the same slot as the button."""
        first, _second = nd2_files
        widget._file_edit.setText(str(first))

        trigger(widget)

        assert widget._path == str(first)
        assert len(widget.viewer.layers) == 2, "every channel, which is the default"
        assert all(layer.name.startswith("first") for layer in widget.viewer.layers)

    def test_it_loads_the_typed_file_and_not_the_stored_one(self, widget, nd2_files) -> None:
        """The file named in the field is the one that loads.

        Opening another file is an addition. Nobody asked for their layers back.
        """
        first, second = nd2_files
        widget.set_path(str(first))
        widget._load_into_napari()
        before = list(widget.viewer.layers)
        assert all(layer.name.startswith("first") for layer in before)

        widget._file_edit.setText(str(second))
        widget._open_typed_path()

        assert widget._path == str(second)
        newest = registry.layers_of(widget.viewer, registry.groups(widget.viewer)[-1])
        assert all(layer.name.startswith("second") for layer in newest)
        assert list(widget.viewer.layers)[:2] == before, "the first file's layers are untouched"
        assert len(widget.viewer.layers) == 4
        assert len(registry.groups(widget.viewer)) == 2


class TestABadPathChangesNothing:
    def _loaded(self, widget, path):
        widget.set_path(str(path))
        widget._load_into_napari()
        return {
            "path": widget._path,
            "sizes": dict(widget._sizes),
            "layers": list(widget.viewer.layers),
            "groups": list(registry.groups(widget.viewer)),
            "channels": widget._selected_channels(),
        }

    def _unchanged(self, widget, before) -> None:
        assert widget._path == before["path"], "the accepted path must not move"
        assert dict(widget._sizes) == before["sizes"], "the preview must not move"
        assert list(widget.viewer.layers) == before["layers"], "no layer added or removed"
        assert list(registry.groups(widget.viewer)) == before["groups"]
        assert widget._selected_channels() == before["channels"], "the selection must not move"

    @pytest.mark.parametrize(
        ("name", "make", "expected"),
        [
            ("empty", lambda d: "   ", "Browse"),
            ("missing", lambda d: d / "not_here.nd2", "does not exist"),
            ("a folder", lambda d: d, "is a folder"),
            ("wrong suffix", lambda d: d / "notes.txt", "not an .nd2 file"),
            ("unreadable", lambda d: d / "broken.nd2", "could not be read"),
        ],
    )
    def test_the_message_names_what_was_wrong(
        self, widget, nd2_files, tmp_path, monkeypatch, name, make, expected
    ) -> None:
        first, _second = nd2_files
        before = self._loaded(widget, first)
        (tmp_path / "notes.txt").write_bytes(b"not an nd2")
        (tmp_path / "broken.nd2").write_bytes(b"not an nd2 either")
        notes: list[str] = []
        widget._notify = notes.append

        if name == "unreadable":
            # The only case that has to reach the reader, so the reader has to be
            # the real one for it. The four above it are refused before any file
            # is opened, which is the point of refusing them there.
            import nd2 as real_nd2

            monkeypatch.setattr(widget_module, "nd2", real_nd2)

        widget._file_edit.setText(str(make(tmp_path)))
        widget._open_typed_path()

        assert notes, "a refusal that says nothing is the failure mode this replaces"
        assert expected in notes[-1], notes[-1]
        self._unchanged(widget, before)

    def test_a_later_load_still_uses_the_accepted_path(self, widget, nd2_files, tmp_path) -> None:
        """The whole point: the draft is not what Load reads.

        The draft stays in the field all the same. It is what the user typed, and
        silently replacing it would hide the mistake.
        """
        first, _second = nd2_files
        self._loaded(widget, first)
        widget._notify = lambda _m: None
        typo = str(tmp_path / "typo.nd2")
        widget._file_edit.setText(typo)
        widget._open_typed_path()
        assert widget._file_edit.text() == typo, "the draft is theirs and stays visible"

        widget._load_into_napari()

        assert len(widget.viewer.layers) == 4
        assert all(layer.name.startswith("first") for layer in widget.viewer.layers)
