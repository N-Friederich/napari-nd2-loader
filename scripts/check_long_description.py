#!/usr/bin/env python3
"""Refuse a distribution whose long description points at a relative path.

PyPI renders the README with no repository behind it, so a relative image or
link such as ``docs/demo.gif`` is a broken image on the description page, and
nothing before the upload says so: ``twine check`` validates that the Markdown
renders, not where its targets point. This reads the long description out of
the built sdist (``PKG-INFO``) and wheel (``METADATA``) and fails on any
Markdown link or image, and any HTML ``src`` or ``href``, whose target is not
an absolute URL or an in-page anchor.

Usage:
    python scripts/check_long_description.py dist/
"""

from __future__ import annotations

import re
import sys
import email
import tarfile
import zipfile
import argparse
from pathlib import Path

MARKDOWN_TARGET = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)")
HTML_TARGET = re.compile(r"""<(?:img|a)\b[^>]*?(?:src|href)\s*=\s*["']([^"']+)""", re.IGNORECASE)
#: A scheme, ``https:``, ``mailto:``, or an in-page anchor. Anything else is a path.
ABSOLUTE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.\-]*:|#)")


def relative_targets(long_description: str) -> list[str]:
    """Every link, image, ``src`` or ``href`` target that is a relative path."""
    found = MARKDOWN_TARGET.findall(long_description) + HTML_TARGET.findall(long_description)
    return sorted({target for target in found if not ABSOLUTE.match(target)})


def long_description_of(metadata: str) -> str:
    """The long description carried by a PKG-INFO or METADATA file."""
    message = email.message_from_string(metadata)
    body = message.get_payload()
    # Metadata 2.1 puts the description in the body. Older writers use a header.
    return body if body.strip() else str(message.get("Description", ""))


def read_metadata(path: str) -> str:
    """The METADATA of a wheel or the PKG-INFO of an sdist, as text."""
    if path.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            (name,) = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            return archive.read(name).decode()
    with tarfile.open(path) as archive:
        (name,) = [n for n in archive.getnames() if n.count("/") == 1 and n.endswith("/PKG-INFO")]
        return archive.extractfile(name).read().decode()


def main(argv: list[str] | None = None) -> int:
    """Check every distribution under the given directory; 1 if any points at a relative path."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dist", help="directory holding the built sdist and wheel")
    args = parser.parse_args(argv)

    paths = sorted(str(found) for pattern in ("*.whl", "*.tar.gz") for found in Path(args.dist).glob(pattern))
    if not paths:
        print(f"no distributions under {args.dist}", file=sys.stderr)
        return 2
    failed = False
    for path in paths:
        offenders = relative_targets(long_description_of(read_metadata(path)))
        if offenders:
            failed = True
            print(f"{path}: long description points at {len(offenders)} relative path(s):")
            for target in offenders:
                print(f"  {target}")
        else:
            print(f"{path}: every link and image target is absolute")
    if failed:
        print("Run scripts/pin_readme_assets.py --ref <tag> before building.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
