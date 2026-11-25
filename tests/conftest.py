"""Say which copy of the package is under test, and refuse to test the wrong one.

A non-editable ``napari_nd2_loader`` sitting in site-packages shadows the checkout for
anything run from a directory other than the repository root, and the failure is
silent: every test still passes, against code nobody edited. A header line naming
the path is not enough, because nobody reads a header that is usually right.

So this does four things.

* It PRINTS the provenance on every run: the resolved package path, the git HEAD
  or the installed version, and the versions of Python and of every library whose
  behaviour this suite makes claims about.
* It refuses to run when the package is not where this run expects it. A source
  run must import the checkout that contains this file. A wheel run, which CI
  asks for with ``NAPARI_ND2_LOADER_REQUIRE_WHEEL=1``, must import site-packages.
* It checks EVERY loaded submodule, not just the package root. A worktree of an
  older commit imports its own ``__init__``, ``_core`` and ``_widget`` while a
  module that did not exist at that commit is supplied by an editable install
  pointing at the checkout. The package root looks right and the measurement is
  of two trees at once.
* It sweeps more than once, and the later sweeps are the ones that catch that.
  At sessionstart only five of this package's eight modules are imported, so the
  strays cannot exist yet. Collection imports every test module, and therefore
  every package module a run will touch.
"""

from __future__ import annotations

import os
import atexit
import shutil
import pathlib
import tempfile
import sysconfig
import subprocess

# Isolate napari's settings file when the caller did not specify one, so running
# pytest locally never mutates a developer's real settings.yaml.
if "NAPARI_CONFIG" not in os.environ:
    _NAPARI_CFG_DIR = tempfile.mkdtemp(prefix="napari-nd2-loader-pytest-")
    os.environ["NAPARI_CONFIG"] = str(pathlib.Path(_NAPARI_CFG_DIR) / "settings.yaml")
    atexit.register(shutil.rmtree, _NAPARI_CFG_DIR, ignore_errors=True)

import pytest

import napari_nd2_loader

#: Set by CI. Anything else, including unset, means a source run.
_REQUIRE_WHEEL = "NAPARI_ND2_LOADER_REQUIRE_WHEEL"

#: The checkout this conftest belongs to. A source run must import this one.
_REPO = pathlib.Path(__file__).resolve().parent.parent


def _package_dir() -> pathlib.Path | None:
    """Where the imported package lives, or None for a namespace package.

    ``__file__`` is None for a namespace package, and a Path built from it raises
    TypeError out of the hook, which pytest reports as INTERNALERROR rather than
    as the refusal this is meant to be.
    """
    origin = getattr(napari_nd2_loader, "__file__", None)
    return pathlib.Path(origin).resolve().parent if origin else None


def _site_packages() -> pathlib.Path:
    return pathlib.Path(sysconfig.get_paths()["purelib"]).resolve()


def _loaded_submodules() -> dict[str, pathlib.Path]:
    """Every ``napari_nd2_loader.*`` module imported so far, and where it came from."""
    import sys

    found = {}
    for name, module in sorted(sys.modules.items()):
        # The dot matters. Without it a sibling distribution called
        # napari_nd2_loader_extras is read as one of ours and refuses the whole session.
        if name != "napari_nd2_loader" and not name.startswith("napari_nd2_loader."):
            continue
        origin = getattr(module, "__file__", None)
        if origin:
            found[name] = pathlib.Path(origin).resolve()
    return found


def _git_head() -> str:
    """The commit under test, or a reason there is not one."""
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO), "describe", "--always", "--dirty", "--abbrev=12"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable ({type(exc).__name__})"
    return out.stdout.strip() or f"unavailable (git said: {out.stderr.strip()})"


def _versions() -> str:
    """Everything this suite makes claims about the behaviour of."""
    import sys
    import importlib

    parts = [f"python {sys.version.split()[0]}"]
    for name in ("napari", "nd2", "dask", "numpy", "npe2", "qtpy"):
        try:
            parts.append(f"{name} {importlib.import_module(name).__version__}")
        except Exception:
            parts.append(f"{name} absent")
    return ", ".join(parts)


def pytest_report_header() -> list[str]:
    """Name the copy under test and the versions it was measured against."""
    wheel = os.environ.get(_REQUIRE_WHEEL) == "1"
    return [
        f"napari_nd2_loader: {_package_dir() or 'no __file__'}",
        f"expecting:  {'the installed wheel' if wheel else 'the checkout at ' + str(_REPO)}",
        f"head:       {_git_head()}",
        f"versions:   {_versions()}",
    ]


def provenance_complaint(
    package: pathlib.Path | None,
    submodules: dict[str, pathlib.Path],
    *,
    repo: pathlib.Path,
    site: pathlib.Path,
    wheel: bool,
) -> str:
    """Why this run must not proceed, or ``""`` when it may.

    A pure function so both branches can be tested directly. Reproducing the real
    thing is awkward: pytest puts the rootdir first on ``sys.path``, which
    happens to defeat the shadowing this guards against, so a test that arranged
    the situation on disk would prove the arrangement rather than the rule.
    """
    expected = site if wheel else repo
    if package is None:
        return (
            "napari_nd2_loader has no __file__, so this run cannot say which copy it imported. "
            "A namespace package or a partially installed one will do that, and either way the "
            "suite would be describing something it cannot name."
        )
    if wheel and site not in package.parents:
        return (
            f"napari_nd2_loader was imported from {package}, which is not under the installed "
            f"site-packages ({site}). CI asked for the wheel, so this run is about to describe "
            "the source tree instead of the artifact that would be published."
        )
    if not wheel and repo not in package.parents:
        return (
            f"napari_nd2_loader was imported from {package}, which is not under the checkout this "
            f"conftest belongs to ({repo}). This is a source run, so it is about to describe a "
            "copy of the package nobody is editing."
        )
    strays = {name: origin for name, origin in submodules.items() if expected not in origin.parents}
    if strays:
        listed = "\n  ".join(f"{name} <- {origin}" for name, origin in sorted(strays.items()))
        return (
            "napari_nd2_loader submodules were imported from more than one tree, so this run would "
            f"measure a mixture of them. Expected everything under {expected}, but:\n  {listed}"
        )
    return ""


def _complain_now(session: pytest.Session) -> None:
    complaint = provenance_complaint(
        _package_dir(),
        _loaded_submodules(),
        repo=_REPO,
        site=_site_packages(),
        wheel=os.environ.get(_REQUIRE_WHEEL) == "1",
    )
    if complaint:
        raise pytest.UsageError(complaint)


def pytest_sessionstart(session: pytest.Session) -> None:
    """Refuse before anything runs, on what is importable this early."""
    _complain_now(session)


def pytest_collection_finish(session: pytest.Session) -> None:
    """And again once every test module has been imported.

    At sessionstart only what ``import napari_nd2_loader`` itself pulls in is loaded,
    which on this package is five of the eight modules: ``_bridge``, ``_widget``,
    ``_settings`` and ``_files`` are all imported later, by the test modules that
    use them, so a tree mixing ``_bridge`` from one checkout with everything else
    from another passes that first sweep.

    Collection imports every test module, so this catches everything those
    modules import at their top level, which is the whole package for a full run.
    It is NOT everything: this suite imports package modules inside test bodies,
    so a run of one file can still reach a module afterwards. That is what the
    third sweep below is for.
    """
    _complain_now(session)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """The last word, on everything the run actually touched.

    The sweep at collection finish covers what the test modules import at their
    top level, and this suite imports package modules inside test bodies too.
    Measured on one file: five package modules at sessionstart, five at collection
    finish, seven by the end, with _widget and _settings arriving in between. So a
    targeted run can mix two trees and be told nothing.

    Too late to refuse the run, which is why it is not the only sweep. It is
    still worth saying, because the alternative is a green result on a tree
    nobody meant to measure.
    """
    complaint = provenance_complaint(
        _package_dir(),
        _loaded_submodules(),
        repo=_REPO,
        site=_site_packages(),
        wheel=os.environ.get(_REQUIRE_WHEEL) == "1",
    )
    if complaint:
        session.exitstatus = 4
        reporter = session.config.pluginmanager.getplugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(f"\nAFTER THE FACT: {complaint}", red=True)


@pytest.fixture(autouse=True)
def _the_singletons_survive_every_test():
    """No test may leave the process holding two different registries.

    ``importlib.reload(napari_nd2_loader._registry)`` replaces ``registry`` and
    ``tickets`` with new instances for the whole process, while _bridge, _files,
    _widget and several test modules all do ``from ._registry import registry``
    and go on holding the originals. Anything reaching a singleton by attribute
    then talks to a different object from the one the assertion reads, which is
    green in one collection order and red under ``-k``, under ``-p randomly``,
    and for anyone running two modules by hand.

    A test that swaps a singleton has to put it back. This says so at the moment
    it does not.
    """
    from napari_nd2_loader import _registry

    before = (_registry.registry, _registry.tickets)
    yield
    after = (_registry.registry, _registry.tickets)
    if after != before:
        pairs = (("registry", before[0], after[0]), ("tickets", before[1], after[1]))
        swapped = [name for name, old, new in pairs if old is not new]
        raise AssertionError(
            f"this test left napari_nd2_loader._registry.{' and .'.join(swapped)} pointing at a new object. "
            "Every module that imported it by name still holds the old one, so the next test that "
            "reaches it by attribute will compare two different registries. Put it back."
        )
