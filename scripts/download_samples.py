#!/usr/bin/env python3
"""Fetch the public ND2 sample the opt-in real-file tests use, on explicit request.

Run it yourself or it never runs:

    python scripts/download_samples.py

Nothing imports this. It lives in ``scripts/`` rather than in the package, so
there is no import path from installing the plugin, from napari discovering it,
or from opening a file to any of this. That is structural rather than a promise:
the package cannot reach a module that is not shipped with it.

The file lands in ``.data/napari-nd2-loader/`` at the repository root, which is
gitignored and pruned from both the wheel and the sdist. Nothing here searches
your home directory or your working directory for anything.

The download goes to a temporary file in the same directory, is checked against
the size and SHA-256 recorded below, and is only renamed into place once both
match. A failed or interrupted fetch therefore leaves no file that a later run
would mistake for a good one.

Provenance for every sample is in docs/SAMPLE_DATA.md.
"""

from __future__ import annotations

import os
import sys
import hashlib
import argparse
import tempfile
import urllib.error
import urllib.request
from typing import NamedTuple
from pathlib import Path
from collections.abc import Callable


class Sample(NamedTuple):
    """One file, and everything needed to know it arrived intact."""

    name: str
    url: str
    size: int
    sha256: str
    description: str


SAMPLES: tuple[Sample, ...] = (
    Sample(
        name="header_test1.nd2",
        url="https://downloads.openmicroscopy.org/images/ND2/jonas/header_test1.nd2",
        size=30_666_752,
        sha256="ab054970ac2872e2616f6cde753512e66fa7057501eb881405ec5727c44a7f31",
        description="T=7 Z=3 C=2 Y=520 X=696 uint16, voxel XY 0.1286349444 um, Z 0.5 um",
    ),
)

#: At the repository root, gitignored and pruned from the wheel and the sdist.
DATA_DIR = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader"

_CHUNK = 1 << 20


def _fetch(url: str, into, progress: bool = True) -> None:
    """Stream ``url`` into an open binary file object."""
    with urllib.request.urlopen(url) as response:
        total = int(response.headers.get("Content-Length") or 0)
        read = 0
        while chunk := response.read(_CHUNK):
            into.write(chunk)
            read += len(chunk)
            if progress and total:
                sys.stderr.write(f"\r  {read / 1e6:7.1f} / {total / 1e6:.1f} MB")
                sys.stderr.flush()
    if progress and total:
        sys.stderr.write("\n")


def _digest(path: Path) -> tuple[int, str]:
    """Byte count and SHA-256 of ``path``, read once."""
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            sha.update(chunk)
            size += len(chunk)
    return size, sha.hexdigest()


def download(
    sample: Sample,
    directory: Path = DATA_DIR,
    *,
    fetch: Callable[[str, object], None] = _fetch,
    force: bool = False,
) -> Path:
    """Put ``sample`` in ``directory`` and return its path.

    Already there and unmodified means nothing is fetched. ``fetch`` is a
    parameter so the verification, the atomic rename and the skip can be tested
    without a network.

    Raises:
        ValueError: if what arrived does not match the recorded size or hash.
    """
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / sample.name

    # A run killed outright cannot reach the finally below, so its partial file
    # stays behind under a dotted name nobody lists. Sweep before fetching.
    for leftover in directory.glob(f".{sample.name}.*.part"):
        leftover.unlink(missing_ok=True)

    if target.exists() and not force:
        size, sha = _digest(target)
        if (size, sha) == (sample.size, sample.sha256):
            print(f"  {sample.name}: already present and verified")
            return target
        print(f"  {sample.name}: present but does not match its recorded hash, fetching again")

    # Same directory as the target, so the rename below cannot cross a filesystem
    # and lose its atomicity.
    handle, temporary_name = tempfile.mkstemp(dir=directory, prefix=f".{sample.name}.", suffix=".part")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as into:
            fetch(sample.url, into)
        size, sha = _digest(temporary)
        if size != sample.size:
            raise ValueError(f"{sample.name}: expected {sample.size} bytes, got {size}")
        if sha != sample.sha256:
            raise ValueError(f"{sample.name}: expected sha256 {sample.sha256}, got {sha}")
        # Atomic, and only after both checks passed.
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"  {sample.name}: fetched and verified ({size} bytes)")
    return target


def main(argv: list[str] | None = None) -> int:
    """Fetch every sample, or say why it could not."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="fetch again even if the file is already there")
    parser.add_argument("--dir", type=Path, default=DATA_DIR, help=f"where to put them (default {DATA_DIR})")
    args = parser.parse_args(argv)

    print(f"napari-nd2-loader samples -> {args.dir}")
    failures = 0
    for sample in SAMPLES:
        try:
            download(sample, args.dir, force=args.force)
        except Exception as exc:
            # Broad on purpose. http.client raises IncompleteRead for a chunked
            # response that stops early, and that is an HTTPException rather than
            # an OSError, so a narrower tuple lets it escape as a traceback and
            # abandons the remaining samples.
            failures += 1
            print(f"  {sample.name}: FAILED, {type(exc).__name__}: {exc}", file=sys.stderr)

    if failures:
        return 1
    print(f"\nSet ND2_TEST_FILES={args.dir} to run the opt-in real-file tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
