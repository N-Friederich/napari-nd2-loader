"""The suite refuses to describe a copy of the package nobody is editing.

A non-editable `napari_nd2_loader` in site-packages shadows the checkout for anything
run from a directory other than the repository root, and every test still passes.
The header line naming the path is already there, and nobody reads a header that
is usually right, so this fails the run instead.

The mixed tree is the last case here. A worktree of an older commit imports its
own `__init__`, `_core` and `_widget`, while `_bridge`, which did not exist at
that commit, is supplied by an editable install pointing at the checkout. The
package root looks correct and the measurement is of two different trees at once.
"""

from __future__ import annotations

from pathlib import Path

from . import conftest
from .conftest import _package_dir, _loaded_submodules, provenance_complaint

REPO = Path("/repo")
SITE = Path("/env/lib/python3.12/site-packages")


def _tree(root: Path, *names: str) -> dict[str, Path]:
    return {f"napari_nd2_loader.{name}": root / "napari_nd2_loader" / f"{name}.py" for name in names}


class TestASourceRun:
    def test_the_checkout_is_accepted(self) -> None:
        assert (
            provenance_complaint(
                REPO / "napari_nd2_loader",
                _tree(REPO, "_core", "_reader"),
                repo=REPO,
                site=SITE,
                wheel=False,
            )
            == ""
        )

    def test_a_shadowing_install_is_refused(self) -> None:
        """site-packages wins and nobody notices."""
        complaint = provenance_complaint(
            SITE / "napari_nd2_loader",
            _tree(SITE, "_core"),
            repo=REPO,
            site=SITE,
            wheel=False,
        )

        assert complaint
        assert "nobody is editing" in complaint
        assert str(SITE) in complaint


class TestAWheelRun:
    def test_site_packages_is_accepted(self) -> None:
        assert (
            provenance_complaint(
                SITE / "napari_nd2_loader",
                _tree(SITE, "_core"),
                repo=REPO,
                site=SITE,
                wheel=True,
            )
            == ""
        )

    def test_the_source_tree_is_refused(self) -> None:
        """CI asks for the artifact, so describing the checkout instead is the same failure."""
        complaint = provenance_complaint(
            REPO / "napari_nd2_loader",
            _tree(REPO, "_core"),
            repo=REPO,
            site=SITE,
            wheel=True,
        )

        assert complaint
        assert "the artifact that would be published" in complaint


class TestAMixedTree:
    def test_one_submodule_from_another_tree_is_refused(self) -> None:
        """The root was right; only walking every loaded submodule catches the mixture.

        An empty submodule map is the control: nothing loaded, nothing to refuse.
        """
        assert provenance_complaint(REPO / "napari_nd2_loader", {}, repo=REPO, site=SITE, wheel=False) == ""

        mixed = _tree(REPO, "_core", "_widget")
        mixed["napari_nd2_loader._bridge"] = Path("/somewhere/else/napari_nd2_loader/_bridge.py")

        complaint = provenance_complaint(REPO / "napari_nd2_loader", mixed, repo=REPO, site=SITE, wheel=False)

        assert "more than one tree" in complaint
        assert "_bridge" in complaint
        # Spelled as this platform spells it: backslashes on Windows.
        assert str(Path("/somewhere/else")) in complaint


class TestTheGuardsOwnMachinery:
    """The guard's own branches, driven directly.

    ``provenance_complaint`` is a pure function and the suite already drives it
    with synthetic paths, so these branches have no excuse for going untested:
    each could otherwise be undone with the suite green.
    """

    def test_a_namespace_package_is_refused_and_does_not_crash_the_hook(self, monkeypatch) -> None:
        """__file__ is None there, and a Path built from it is an INTERNALERROR.

        The crash is in ``_package_dir``, not in the complaint: it has to give
        None rather than raise, and the complaint for None has to name the reason.
        """
        import napari_nd2_loader

        monkeypatch.setattr(napari_nd2_loader, "__file__", None, raising=False)

        assert _package_dir() is None

        complaint = provenance_complaint(None, {}, repo=Path("/repo"), site=Path("/site"), wheel=False)

        assert complaint
        assert "__file__" in complaint

    def test_the_package_dir_is_the_directory_and_not_the_init_file(self) -> None:
        """Without the .parent every path comparison compares the wrong thing."""
        found = _package_dir()

        assert found is not None
        assert found.name == "napari_nd2_loader"
        assert found.is_dir(), found

    def test_a_sibling_distribution_is_not_read_as_one_of_ours(self, monkeypatch) -> None:
        """The dot. Without it napari_nd2_loader_extras is read as one of ours and refuses
        the whole session.

        The package and a real submodule are the positive control, so this cannot
        pass on a dead sweep.
        """
        import sys
        import types

        import napari_nd2_loader._registry  # noqa: F401 - imported for the sweep to find

        stray = types.ModuleType("napari_nd2_loader_extras")
        stray.__file__ = "/somewhere/else/napari_nd2_loader_extras/__init__.py"
        monkeypatch.setitem(sys.modules, "napari_nd2_loader_extras", stray)

        loaded = _loaded_submodules()

        assert "napari_nd2_loader_extras" not in loaded
        assert "napari_nd2_loader" in loaded
        assert "napari_nd2_loader._registry" in loaded

    def test_the_run_is_swept_a_third_time_when_it_ends(self) -> None:
        """A module imported inside a test body arrives after the second sweep."""
        assert hasattr(conftest, "pytest_sessionfinish")
