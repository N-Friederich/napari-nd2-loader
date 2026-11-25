#!/usr/bin/env python3
"""Pin the README's relative paths and asset URLs to one ref, for packaging only.

The committed README points at its images and files with repository-relative
paths, ``docs/demo.gif``, so that github.com renders them for anyone who can
see the repository, public or not. PyPI and napari-hub render the README
detached from the repository, where a relative path resolves to nothing, so at
build time every relative image becomes an absolute ``raw.githubusercontent.com``
URL and every relative document link becomes a ``github.com/.../blob/...`` URL
pinned to the release tag, and any such URL already in the file, pinned to
whatever ref, is re-pointed at the same tag.

Pinning to a ref rather than to ``main`` matters: a release's description page
should keep showing the image that release shipped with, not whatever ``main``
points at a year later.

This runs in CI immediately before ``python -m build`` and the change is thrown
away afterwards. It is never committed. Running it twice is the same as once.

Usage:
    python scripts/pin_readme_assets.py --ref v0.1.0
    python scripts/pin_readme_assets.py --ref "$GITHUB_SHA" --check
"""

from __future__ import annotations

import re
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
RAW_BASE = "https://raw.githubusercontent.com/N-Friederich/napari-nd2-loader"
BLOB_BASE = "https://github.com/N-Friederich/napari-nd2-loader/blob"

# Markdown link and image targets that point into this repository, whether
# written relative (anything that is not a URL with a scheme or an in-page
# anchor) or already pinned to any ref. Matching both forms is what makes a
# second run a no-op. Images use raw.githubusercontent.com so PyPI renders
# them inline; document links use github.com/.../blob/... so clicking them on
# PyPI opens rendered Markdown instead of raw text.
TARGET = re.compile(
    r"(!?\[[^\]]*\]\()"
    r"(?:(?:https://raw\.githubusercontent\.com/N-Friederich/napari-nd2-loader|https://github\.com/N-Friederich/napari-nd2-loader/blob)/[^/\s)]+/)?"
    r"(?![A-Za-z][A-Za-z0-9+.\-]*:|#)"
    r"([^)\s]+)(\))"
)


def rewrite(text: str, ref: str) -> tuple[str, list[str]]:
    """Return the rewritten text and the URLs it now points at."""
    urls: list[str] = []

    def replace(match: re.Match[str]) -> str:
        prefix = match.group(1)
        base = RAW_BASE if prefix.startswith("!") else BLOB_BASE
        url = f"{base}/{ref}/{match.group(2)}"
        urls.append(url)
        return f"{prefix}{url}{match.group(3)}"

    return TARGET.sub(replace, text), urls


def main(argv: list[str] | None = None) -> int:
    """Rewrite the working-tree README in place, or report what it would do."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, help="tag or commit sha to pin the URLs to")
    parser.add_argument("--check", action="store_true", help="print the URLs and write nothing")
    args = parser.parse_args(argv)

    if not args.ref.strip():
        parser.error("--ref must not be empty")

    original = README.read_text()
    rewritten, urls = rewrite(original, args.ref)

    if not urls:
        # Not a failure: a README that points at nothing in the repository is fine.
        print("no repository paths found; nothing to rewrite")
        return 0

    for url in urls:
        print(url)
    if not args.check:
        README.write_text(rewritten)
        print(f"rewrote {len(urls)} asset path(s) in README.md, pinned to {args.ref}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
