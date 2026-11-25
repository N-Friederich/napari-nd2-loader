"""Nothing this plugin owns materialises a layer's data after it is in a viewer.

Two concurrent computes on one array from ``nd2.ND2File.to_dask()`` segfault the
process. napari serialises its own slicing behind a single worker,
so it cannot collide with itself, but it cannot serialise a compute it does not
own. A second compute path over an inserted layer's array is therefore the whole
hazard, and the audit is the proof rather than any one removal.

Every materialisation this package performs is listed below with why it is safe.
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

import napari_nd2_loader

#: The package AS IMPORTED, not a path guessed from where the tests live. Derived
#: from the tests directory it points at nothing when the suite runs from a built
#: wheel outside the checkout, which is the run CI makes, and every AST scan in
#: this file then walks an empty glob and passes. It also reads the copy actually
#: under test, which is the rule the provenance guard applies to everything else.
PACKAGE = pathlib.Path(napari_nd2_loader.__file__).resolve().parent

#: Functions a materialising call is allowed to appear in. Everything here runs
#: before any layer exists for the array it touches, which is the whole
#: distinction the audit is about. A call in any other function is unaudited even
#: if a call of the same name elsewhere in the file is fine. Keyed on (file,
#: function, name): on (file, name) alone a post-insertion np.asarray in
#: _widget.py is indistinguishable from the pre-insertion one two hundred lines
#: above it.
AUDITED = {
    (
        "_core.py",
        "_compute_sampled_plane",
        "compute",
    ): "synchronous sample of 1-3 frames before insertion for initial contrast limits",
    (
        "_core.py",
        "_compute_sampled_plane",
        "np.asarray",
    ): "converts a sampled pre-insertion plane for initial contrast limits",
    (
        "_core.py",
        "_compute_sampled_plane",
        "asarray",
    ): "the same call, recorded under its bare name",
    (
        "_core.py",
        "_percentiles_from_samples",
        "np.asarray",
    ): "flattens already-sampled planes in memory for contrast percentiles",
    (
        "_core.py",
        "_percentiles_from_samples",
        "asarray",
    ): "the same call, recorded under its bare name",
    (
        "_core.py",
        "_sample_layer_planes",
        "_compute_sampled_plane",
    ): "pre-insertion plane sampler calling the audited frame sampler",
    (
        "_core.py",
        "sampled_contrast_limits",
        "_sample_layer_planes",
    ): "pre-insertion single-layer contrast sampler calling the plane sampler",
    (
        "_core.py",
        "sampled_channel_contrast_limits",
        "_sample_layer_planes",
    ): "pre-insertion pooled multi-position contrast sampler calling the plane sampler",
    (
        "_core.py",
        "_sample_position_channel_planes",
        "_sample_layer_planes",
    ): "single-channel delegation inside the pre-insertion position sampler",
    (
        "_core.py",
        "_sample_position_channel_planes",
        "_compute_sampled_plane",
    ): "pre-insertion frame-shared contrast sampler calling the audited frame sampler",
    (
        "_core.py",
        "sampled_position_contrast_limits",
        "_sample_position_channel_planes",
    ): "pre-insertion position contrast sampler calling the frame-shared sampler",
    (
        "_core.py",
        "sampled_positions_contrast_limits",
        "_sample_position_channel_planes",
    ): "pre-insertion pooled multi-position lazy contrast sampler calling the frame-shared sampler",
    (
        "_reader.py",
        "_read_one",
        "sampled_contrast_limits",
    ): "drop reader contrast fallback on arrays before layer tuples are returned",
    (
        "_reader.py",
        "_arrays_for_first_position",
        "sampled_contrast_limits",
    ): "drop reader contrast sampling on P=0 arrays before layer tuples are returned",
    (
        "_reader.py",
        "_arrays_for_first_position",
        "sampled_position_contrast_limits",
    ): "drop reader frame-shared contrast sampling on lazy P=0 before splitting channels",
    (
        "_reader.py",
        "_materialize_channels",
        "np.asarray",
    ): "eager per-block read of P=0 wanted channels, before insertion",
    ("_reader.py", "_materialize_channels", "asarray"): "the same call, recorded under its bare name",
    ("_reader.py", "_materialize_channels", "compute"): "per-block compute of P=0 wanted channels, before insertion",
    (
        "_widget.py",
        "_prepare_selection",
        "sampled_channel_contrast_limits",
    ): "widget Load/Update eager pooled contrast sampling before layers are inserted",
    (
        "_widget.py",
        "_prepare_selection",
        "sampled_positions_contrast_limits",
    ): "widget Load/Update lazy pooled frame-shared contrast sampling before layers are inserted",
    ("_widget.py", "_prepare_selection", "np.asarray"): "eager read and eager compute, before the layer is added",
    ("_widget.py", "_prepare_selection", "asarray"): "the same call, recorded under its bare name",
    ("_widget.py", "_prepare_selection", "compute"): "arr.compute() on a lazy array being made eager, before insertion",
    ("_widget.py", "_zoom_with_ram_guard", "zoom"): "scipy resample of an array already in memory, before insertion",
}


def _package_sources() -> list[pathlib.Path]:
    """Every module of the package, and never an empty list in silence.

    A scan over nothing passes, which is worse than no scan at all because the
    green reads as coverage.
    """
    found = sorted(PACKAGE.glob("*.py"))
    assert found, f"no package sources found under {PACKAGE}, so this scan would prove nothing"
    return found


def _materialising_calls() -> set[tuple[str, str, str]]:
    """Every ``.compute()``, ``np.asarray``, ``np.array``, ``persist`` in the package.

    Keyed by the function it sits in, because "before the layer is added" is a
    fact about the function and not about the file.

    Both spellings of an attribute call are recorded. With only the dotted one,
    ``arr.compute()`` on a plain local registers as ``arr.compute``, which is in
    no audit list and so is never checked, and a post-insertion compute passes as
    long as its receiver is a local name.
    """
    found: set[tuple[str, str, str]] = set()
    watched = {
        "compute",
        "persist",
        "np.asarray",
        "np.array",
        "dask.compute",
        "zoom",
        "asarray",
        "array",
        "_compute_sampled_plane",
        "_sample_layer_planes",
        "_sample_position_channel_planes",
        "sampled_contrast_limits",
        "sampled_channel_contrast_limits",
        "sampled_position_contrast_limits",
        "sampled_positions_contrast_limits",
    }
    for path in _package_sources():
        tree = ast.parse(path.read_text())
        holder: dict[int, str] = {}
        for parent in ast.walk(tree):
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(parent):
                    holder.setdefault(id(child), parent.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            names = set()
            if isinstance(func, ast.Attribute):
                names.add(func.attr)
                if isinstance(func.value, ast.Name):
                    names.add(f"{func.value.id}.{func.attr}")
            elif isinstance(func, ast.Name):
                names.add(func.id)
            where = holder.get(id(node), "<module>")
            found.update((path.name, where, name) for name in names & watched)
    return found


def test_every_materialising_call_is_one_the_audit_knows_about() -> None:
    """A new one has to be added here deliberately, with its reason.

    Checked in both directions over the one sweep: an audited call that has since
    been deleted or moved leaves an entry claiming a reason for something that is
    not there, which is how a list stops describing the code it audits.
    """
    found = _materialising_calls()
    unexpected = found - set(AUDITED)
    assert not unexpected, (
        f"unaudited materialisation: {sorted(unexpected)}. "
        "If it runs after a layer is in a viewer it can segfault the process. "
        "Add it to AUDITED with why it is safe, or move it before insertion."
    )
    missing = set(AUDITED) - found
    assert not missing, f"AUDITED describes calls that are gone: {sorted(missing)}"


def test_nothing_listens_to_the_viewer_for_display_changes() -> None:
    """Nothing of ours connects to ndisplay.

    A hook on the display mode is a compute over an array a layer already holds,
    and it arrives after the allocation it would warn about: napari reads 2
    blocks before a dialog raised from that hook is answered. The estimate lives
    in the widget's memory line instead.

    Checked over the parsed source rather than over the text, because grepping
    for the word also matches the prose describing it.
    """
    assert not (PACKAGE / "_viewer_hooks.py").exists()
    for path in _package_sources():
        reached = {node.attr for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Attribute)}
        assert "ndisplay" not in reached, f"{path.name} still reaches for ndisplay"


class TestTheMemoryLineEstimatesThe3dPull:
    def test_the_memory_line_says_what_3d_will_pull(self, qtbot, monkeypatch) -> None:
        import napari_nd2_loader._widget as widget_module
        from napari_nd2_loader._widget import ND2ReaderWidget

        from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

        patch_nd2_file(
            monkeypatch,
            widget_module,
            make_nd2_class(np.zeros((3, 4, 8, 6), np.uint16), ("T", "Z", "Y", "X"), channel_names=()),
        )
        widget = ND2ReaderWidget(FakeViewer())
        qtbot.addWidget(widget)
        widget.set_path("/data/sample.nd2")
        widget._memory_lazy_radio.setChecked(True)
        widget._update_result_shape_labels()

        assert "3D" in widget._strategy_label.text()
        assert "3D" in widget._summary_label.text()

    def _widget_with_free(self, qtbot, monkeypatch, free):
        """A lazy 3D selection, against a chosen amount of free memory."""
        import napari_nd2_loader._widget as widget_module
        from napari_nd2_loader._widget import ND2ReaderWidget

        from ._fakes import FakeViewer, make_nd2_class, patch_nd2_file

        patch_nd2_file(
            monkeypatch,
            widget_module,
            make_nd2_class(np.zeros((3, 4, 8, 6), np.uint16), ("T", "Z", "Y", "X"), channel_names=()),
        )
        monkeypatch.setattr(widget_module, "available_ram_bytes", lambda: free)
        widget = ND2ReaderWidget(FakeViewer())
        qtbot.addWidget(widget)
        widget.set_path("/data/sample.nd2")
        widget._memory_lazy_radio.setChecked(True)
        widget._update_result_shape_labels()
        return widget

    def test_a_large_volume_against_little_memory_is_shown_as_a_warning(self, qtbot, monkeypatch) -> None:
        """Above the threshold the figure gets an icon and a colour, not more prose."""
        widget = self._widget_with_free(qtbot, monkeypatch, free=1000)

        message = widget._volume_warning.message()
        assert message
        assert "Switching to 3D" in message
        assert "%" in message, "the share of free memory is the point, not the raw figure"

    def test_no_threshold_is_invented_when_free_memory_cannot_be_read(self, qtbot, monkeypatch) -> None:
        """A fraction of an unknown number is not a number."""
        widget = self._widget_with_free(qtbot, monkeypatch, free=None)

        assert widget._volume_warning.message() == ""
        assert "3D" in widget._summary_label.text()

    def test_an_eager_load_is_never_warned_about(self, qtbot, monkeypatch) -> None:
        """The array is already in memory, so the display mode costs nothing."""
        widget = self._widget_with_free(qtbot, monkeypatch, free=1000)
        assert widget._volume_warning.message(), "the lazy case is the control"

        widget._memory_eager_radio.setChecked(True)
        widget._update_result_shape_labels()

        assert widget._volume_warning.message() == ""

    def test_the_warning_follows_the_threshold_rather_than_a_fixed_number(self, qtbot, monkeypatch) -> None:
        """8 GiB is most of a laptop and nothing on a workstation."""
        import napari_nd2_loader._widget as widget_module

        widget = self._widget_with_free(qtbot, monkeypatch, free=1000)
        pull = widget._volume_pull_bytes(widget.resolve_strategy())
        fraction = widget_module.ND2ReaderWidget.VOLUME_WARNING_FRACTION

        # Exactly on the line, which the comparison admits, and one byte either
        # side of it. Without the exact case, flipping <= to < changes nothing
        # any test can see.
        exact = int(pull / fraction)
        assert pull == fraction * exact, "the arithmetic has to land exactly, or this proves nothing"

        for free, expected, why in (
            (exact + 1, "", "one byte more free than the threshold needs"),
            (exact, "", "exactly on the line, which is not over it"),
            (exact - 1, "message", "one byte under"),
        ):
            monkeypatch.setattr(widget_module, "available_ram_bytes", lambda free=free: free)
            widget._update_result_shape_labels()
            got = widget._volume_warning.message()
            assert bool(got) == bool(expected), f"{why}: {got!r}"

    def test_zero_free_memory_does_not_divide_by_zero(self, qtbot, monkeypatch) -> None:
        """Zero free bytes is a denominator, and the guard has to exclude it as well as None."""
        widget = self._widget_with_free(qtbot, monkeypatch, free=0)

        assert widget._volume_warning.message() == "", "no share to quote against nothing"


def test_the_reader_is_qt_free_when_imported_headless() -> None:
    """The core and every headless path stay Qt-free.

    The GUI adapter imports Qt lazily and only once GUI eligibility is
    established, so this says nothing about the bridge. It says the data path
    never needs a display.
    """
    import sys
    import subprocess

    code = (
        "import sys, napari_nd2_loader, napari_nd2_loader._reader, "
        "napari_nd2_loader._core, napari_nd2_loader._registry; "
        "print(any(m.startswith(('qtpy', 'PyQt', 'PySide')) for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert out.stdout.strip() == "False", out.stdout + out.stderr


class TestTheLazyArrayIsNotResourceBacked:
    """The wrapper is what segfaults, so this package does not use it.

    ``to_dask()`` defaults to ``wrapper=True``, returning a ResourceBackedDaskArray
    that reopens the file on demand: 10/10 SIGSEGV under four concurrent computes
    against 0/10 for the plain array, and napari slices lazy layers from its own
    worker.

    Both entry points are checked, because the reader and the widget's Load build
    their arrays separately and either can ship the wrapper on its own.
    """

    def test_the_reader_ships_a_plain_dask_array(self) -> None:
        from tests.test_reader_contract import SAMPLE

        if not SAMPLE.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")
        from napari_nd2_loader._reader import reader_function

        data = reader_function(str(SAMPLE))[0][0]

        assert type(data).__module__.startswith("dask.array"), type(data)
        assert "resource_backed" not in type(data).__module__

    def test_the_widget_ships_one_too(self, qtbot) -> None:
        from napari.components import ViewerModel

        from napari_nd2_loader._widget import ND2ReaderWidget
        from tests.test_reader_contract import SAMPLE

        if not SAMPLE.exists():
            pytest.skip("run scripts/download_samples.py for the real ND2 this needs")

        widget = ND2ReaderWidget(ViewerModel())
        qtbot.addWidget(widget)
        widget.set_path(str(SAMPLE))
        widget._memory_lazy_radio.setChecked(True)
        widget._load_into_napari()

        data = widget.viewer.layers[0].data
        assert type(data).__module__.startswith("dask.array"), type(data)

    def test_lazy_kwargs_says_what_it_is_supposed_to_say(self) -> None:
        """Checked separately, because the scan below accepts the spread by name.

        Without this, emptying LAZY_KWARGS passes every call-site check by
        construction and puts the segfaulting wrapper back on a green suite.
        """
        from napari_nd2_loader._core import LAZY_KWARGS

        assert LAZY_KWARGS == {"wrapper": False, "copy": True}

    def test_every_to_dask_call_in_the_package_passes_the_safe_arguments(self) -> None:
        """Including the chunksize lookups, which build a wrapper only to read one
        attribute off it and drop it.

        A bare ``**something`` is not enough: the spread has to be the dict from
        _core, whose contents the test above pins. Accepting any spread means
        emptying that dict satisfies this scan without changing a character here.

        Three spellings are accepted, because all three are correct: the plain
        name, ``**_core.LAZY_KWARGS``, and a renaming import. The runtime check
        below is what stops a module from satisfying the name while binding it to
        something else.
        """
        import ast

        offenders = []
        for path in _package_sources():
            tree = ast.parse(path.read_text())
            # from ._core import LAZY_KWARGS as _K
            aliases = {
                alias.asname or alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
                for alias in node.names
                if alias.name == "LAZY_KWARGS"
            } or {"LAZY_KWARGS"}
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if not (isinstance(func, ast.Attribute) and func.attr == "to_dask"):
                    continue
                spread = any(
                    kw.arg is None
                    and (
                        (isinstance(kw.value, ast.Name) and kw.value.id in aliases)
                        or (isinstance(kw.value, ast.Attribute) and kw.value.attr == "LAZY_KWARGS")
                    )
                    for kw in node.keywords
                )
                # The VALUES, not just the names. Checking only that the two
                # keywords exist admits to_dask(wrapper=True, copy=True), which
                # is the segfaulting wrapper back, spelled out in full.
                named = {kw.arg: kw.value for kw in node.keywords if kw.arg}

                def _is(value, wanted) -> bool:
                    return isinstance(value, ast.Constant) and value.value is wanted

                explicit = _is(named.get("wrapper"), False) and _is(named.get("copy"), True)
                if not spread and not explicit:
                    offenders.append(f"{path.name}:{node.lineno}")
        assert offenders == [], f"to_dask called without LAZY_KWARGS at {offenders}"

    def test_no_module_binds_the_name_to_a_dict_of_its_own(self) -> None:
        """The scan above reads a NAME, so the name has to mean one thing.

        A module-local ``LAZY_KWARGS = {}`` satisfies every textual check in this
        file and puts the segfaulting wrapper back, which is the same defect the
        empty-dict pin exists to prevent, one level of indirection along. This is
        asked of the imported objects rather than of the source, so a rebinding
        cannot spell its way past it.
        """
        import importlib

        from napari_nd2_loader import _core

        wrong = []
        for path in _package_sources():
            if path.stem == "__init__":
                continue
            module = importlib.import_module(f"napari_nd2_loader.{path.stem}")
            for name, value in vars(module).items():
                if not isinstance(value, dict):
                    continue
                if name.endswith("LAZY_KWARGS") and value is not _core.LAZY_KWARGS:
                    wrong.append(f"napari_nd2_loader.{path.stem}.{name}")
        assert wrong == [], f"these are not the one dict from _core: {wrong}"
