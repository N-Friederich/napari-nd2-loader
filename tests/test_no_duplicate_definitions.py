"""No name in the package is defined twice.

Ruff's F811 already reports this, and the project selects it, but F811 only
speaks when ruff is run. The failure it guards against is an editing mistake
rather than a lint gap: an index-based rewrite that appends a second copy of a
module leaves duplicate methods silently shadowing the originals, nothing fails,
and the only signal is a coverage drop.

So the same rule is asserted from inside the test suite, where it runs on every
change. A duplicate that reaches this point is a rewrite that went wrong, not a
style question.

Overloads and property accessors are legitimate re-definitions of one name, so
they are not counted. The package has none today. Excluding them keeps the test
from becoming the reason not to add one.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import napari_nd2_loader

#: Located through the import rather than as a path beside the tests, so this
#: runs against whatever is actually installed. Resolved relatively it skips
#: silently when the suite runs from outside the source tree, which is how the
#: Qt/napari matrix runs it.
PACKAGE = Path(napari_nd2_loader.__file__).resolve().parent
_SOURCES = sorted(PACKAGE.glob("*.py"))

#: Decorators under which a repeated name is intentional rather than a mistake.
_REDEFINING_DECORATORS = frozenset({"setter", "getter", "deleter", "overload"})

_DEFINITION = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _decorator_names(node: ast.AST) -> set[str]:
    """Every decorator on ``node``, reduced to its final attribute or name."""
    names: set[str] = set()
    for decorator in getattr(node, "decorator_list", []):
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute):
            names.add(target.attr)
        elif isinstance(target, ast.Name):
            names.add(target.id)
    return names


def _duplicates_in(body: list[ast.stmt], scope: str, path: Path) -> list[str]:
    """Names defined more than once directly in one scope's body."""
    seen: set[str] = set()
    found: list[str] = []
    for node in body:
        if not isinstance(node, _DEFINITION):
            continue
        if _decorator_names(node) & _REDEFINING_DECORATORS:
            continue
        if node.name in seen:
            found.append(f"{path.name}:{node.lineno} {scope}{node.name}")
        seen.add(node.name)
    return found


def _duplicate_definitions(path: Path) -> list[str]:
    """Duplicate module-level and per-class definitions in one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = _duplicates_in(tree.body, "", path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            found.extend(_duplicates_in(node.body, f"{node.name}.", path))
    return found


def test_the_package_sources_were_found() -> None:
    """An empty parameter set skips silently, which would hide the test below.

    Named files rather than ``assert _SOURCES``: the glob sits beside
    ``napari_nd2_loader.__file__``, so it finds ``__init__.py`` for any import that
    succeeds at all and a bare truthiness check cannot fail from inside a source
    checkout. Naming every module the scan is for means an install carrying no
    sources, or a module renamed out from under the scan, says so instead of
    quietly checking less.
    """
    found = {path.name for path in _SOURCES}
    wanted = {"_core.py", "_reader.py", "_widget.py", "_files.py", "_registry.py"}
    assert wanted <= found, f"missing {sorted(wanted - found)} under {PACKAGE}"


@pytest.mark.parametrize("path", _SOURCES, ids=lambda p: p.name)
def test_no_name_is_defined_twice(path: Path) -> None:
    assert _duplicate_definitions(path) == []
