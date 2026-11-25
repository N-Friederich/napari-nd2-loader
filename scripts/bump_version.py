#!/usr/bin/env python3
"""Set the release version in every file that has to agree about it.

The version lives in four places, and the release workflow refuses to publish
when they disagree. Editing them by hand is how they end up disagreeing, so this
sets them together:

    pyproject.toml    project.version
    CITATION.cff      version
    CITATION.cff      date-released
    CHANGELOG.md      the "[Unreleased]" heading becomes "[X.Y.Z] - <date>"

Nothing is committed and nothing is tagged. The script writes the files, prints
the diff, and stops -- reviewing that diff is the point of the step.

Usage:
    python scripts/bump_version.py 0.1.0
    python scripts/bump_version.py 0.1.0 --date 2026-09-01
    python scripts/bump_version.py 0.1.0 --dry-run
"""

from __future__ import annotations

import re
import sys
import argparse
import datetime as dt
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# PEP 440 is larger than this, but a release tag for this project is a plain
# three-part version, and accepting more here would let a typo through into a
# tag that cannot be taken back.
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


class BumpError(RuntimeError):
    """A file did not contain what this script needs to rewrite."""


def _sub_once(text: str, pattern: str, replacement: str, what: str) -> str:
    """Apply exactly one substitution, or say which file expectation broke."""
    new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if count != 1:
        raise BumpError(f"{what}: expected exactly one match for {pattern!r}, found {count}")
    return new_text


def bump_pyproject(version: str) -> tuple[Path, str]:
    """Set project.version, the value the release workflow compares the tag against."""
    path = ROOT / "pyproject.toml"
    text = path.read_text()
    return path, _sub_once(
        text,
        r'^version = "[^"]+"',
        f'version = "{version}"',
        "pyproject.toml",
    )


def bump_citation(version: str, date: str) -> tuple[Path, str]:
    """Set version and date-released together, since the guard checks both."""
    path = ROOT / "CITATION.cff"
    text = path.read_text()
    text = _sub_once(text, r"^version: .+$", f"version: {version}", "CITATION.cff version")
    text = _sub_once(
        text,
        r"^date-released: .+$",
        f'date-released: "{date}"',
        "CITATION.cff date-released",
    )
    return path, text


def bump_changelog(version: str, date: str) -> tuple[Path, str]:
    """Turn the Unreleased heading into this version's, and start a fresh one.

    The link definitions at the bottom are rewritten too, so the compare link
    keeps pointing at the version that was actually released.
    """
    path = ROOT / "CHANGELOG.md"
    text = path.read_text()

    if re.search(rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}", text, re.M):
        raise BumpError(f"CHANGELOG.md already has a dated section for {version}")

    # A section already headed "[X.Y.Z] - unreleased" is renamed in place.
    # Otherwise the [Unreleased] heading becomes the new version.
    dated = f"## [{version}] - {date}"
    if re.search(rf"^## \[{re.escape(version)}\] - unreleased", text, re.M):
        text = _sub_once(
            text,
            rf"^## \[{re.escape(version)}\] - unreleased",
            dated,
            "CHANGELOG.md",
        )
    else:
        text = _sub_once(
            text,
            r"^## \[Unreleased\]\s*$",
            f"## [Unreleased]\n\n{dated}",
            "CHANGELOG.md",
        )

    text = _sub_once(
        text,
        r"^\[Unreleased\]: .*$",
        f"[Unreleased]: https://github.com/N-Friederich/napari-nd2-loader/compare/v{version}...HEAD",
        "CHANGELOG.md Unreleased link",
    )
    if not re.search(rf"^\[{re.escape(version)}\]: ", text, re.M):
        text = text.rstrip("\n") + (
            f"\n[{version}]: https://github.com/N-Friederich/napari-nd2-loader/releases/tag/v{version}\n"
        )
    return path, text


def main(argv: list[str] | None = None) -> int:
    """Rewrite every version-bearing file, then show the diff without committing it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="the release version, e.g. 0.1.0")
    parser.add_argument(
        "--date",
        default=dt.date.today().isoformat(),
        help="release date as YYYY-MM-DD (default: today, in this machine's timezone)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    args = parser.parse_args(argv)

    if not VERSION_PATTERN.match(args.version):
        parser.error(f"{args.version!r} is not a three-part version like 0.1.0")
    try:
        dt.date.fromisoformat(args.date)
    except ValueError:
        parser.error(f"{args.date!r} is not a date in YYYY-MM-DD form")

    try:
        edits = [
            bump_pyproject(args.version),
            bump_citation(args.version, args.date),
            bump_changelog(args.version, args.date),
        ]
    except BumpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for path, new_text in edits:
        if args.dry_run:
            print(f"would write {path.relative_to(ROOT)}")
        else:
            path.write_text(new_text)

    if args.dry_run:
        return 0

    print(f"set version {args.version}, released {args.date}\n")
    subprocess.run(["git", "--no-pager", "diff", "--", *[str(p) for p, _ in edits]], cwd=ROOT, check=False)
    print(
        "\nNothing was committed. Review the diff, then:\n"
        f"    git commit -am 'Release {args.version}'\n"
        f"    git tag -a v{args.version} -m 'napari-nd2-loader {args.version}'\n"
        f"    git push origin main v{args.version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
