"""The README re-pin: relative paths and pinned URLs both come out pinned to one ref.

The committed README points at its media with repository-relative paths, so
github.com renders them on a private repository. The packaged README must not,
because PyPI renders it with no repository behind it. This pins the rewrite
that turns one into the other, both directions of it, and that nothing else in
the file is touched.
"""

from __future__ import annotations

import sys
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "pin_readme_assets.py"

if not _SCRIPT.exists():  # pragma: no cover - only in an unpacked sdist, which prunes scripts/
    pytest.skip("scripts/pin_readme_assets.py is pruned from the sdist", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("pin_readme_assets", _SCRIPT)
pinner = importlib.util.module_from_spec(_spec)
sys.modules["pin_readme_assets"] = pinner
_spec.loader.exec_module(pinner)

RAW_BASE = "https://raw.githubusercontent.com/N-Friederich/napari-nd2-loader"
BLOB_BASE = "https://github.com/N-Friederich/napari-nd2-loader/blob"

SAMPLE = """\
![demo](docs/demo.gif)
[data](docs/SAMPLE_DATA.md) and [licence](LICENSE)
![old](https://raw.githubusercontent.com/N-Friederich/napari-nd2-loader/0123456/docs/screenshot-panel.png)
[old-doc](https://github.com/N-Friederich/napari-nd2-loader/blob/0123456/docs/DETAILS.md)
[napari](https://napari.org) [pypi](https://pypi.org/project/napari-nd2-loader/) [anchor](#citing) [mail](mailto:x@y.z)
"""


def test_relative_paths_become_absolute_urls_pinned_to_the_ref() -> None:
    text, _ = pinner.rewrite(SAMPLE, "v0.1.0")

    assert f"![demo]({RAW_BASE}/v0.1.0/docs/demo.gif)" in text
    assert f"[data]({BLOB_BASE}/v0.1.0/docs/SAMPLE_DATA.md)" in text
    assert f"[licence]({BLOB_BASE}/v0.1.0/LICENSE)" in text
    assert "](docs/" not in text and "](LICENSE)" not in text


def test_a_url_pinned_to_another_ref_is_re_pointed() -> None:
    text, _ = pinner.rewrite(SAMPLE, "v0.1.0")

    assert f"![old]({RAW_BASE}/v0.1.0/docs/screenshot-panel.png)" in text
    assert f"[old-doc]({BLOB_BASE}/v0.1.0/docs/DETAILS.md)" in text
    assert "0123456" not in text


def test_other_urls_and_anchors_are_left_alone() -> None:
    text, urls = pinner.rewrite(SAMPLE, "v0.1.0")

    assert "[napari](https://napari.org)" in text
    assert "[pypi](https://pypi.org/project/napari-nd2-loader/)" in text
    assert "[anchor](#citing)" in text
    assert "[mail](mailto:x@y.z)" in text
    assert len(urls) == 5, urls


def test_running_it_twice_is_the_same_as_once() -> None:
    once, _ = pinner.rewrite(SAMPLE, "v0.1.0")
    twice, _ = pinner.rewrite(once, "v0.1.0")

    assert twice == once


def test_the_committed_readme_has_only_relative_repository_paths() -> None:
    """Relative paths only, because the build is what makes them absolute.

    github.com renders relative paths on a private repository. An absolute raw
    URL committed by hand silently breaks for a collaborator.
    """
    readme = pinner.README.read_text()

    assert "raw.githubusercontent.com/N-Friederich/napari-nd2-loader" not in readme
    _, urls = pinner.rewrite(readme, "v0.1.0")
    assert {url.rsplit("/", 1)[-1] for url in urls} >= {"demo.gif", "screenshot-panel.png", "screenshot-loaded.png"}
