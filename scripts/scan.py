#!/usr/bin/env python3
"""Mechanical de-slop scanner. No model, no network, no judgement calls.

Two severities. FAIL is objective and blocks: a character outside the
whitelist, an AI attribution trailer in a commit message. WARN is a candidate
for a human pass: register words, prose semicolons, docstrings that narrate
history.

Exit status is 1 when anything FAILs and 0 otherwise, so WARN never blocks a
commit on a judgement that belongs to a person.
"""

from __future__ import annotations

import io
import re
import ast
import sys
import json
import token
import argparse
import tokenize
import subprocess
import unicodedata
from pathlib import Path

TEXT_SUFFIXES = {
    ".py",
    ".pyi",
    ".md",
    ".rst",
    ".txt",
    ".toml",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".json",
    ".sh",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".tex",
    ".bib",
}

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
}

#: Allowed beyond printable ASCII when no allowlist file is found. Deliberately
#: tiny: micro sign, multiplication sign, degree sign.
DEFAULT_ALLOWED = "\u00b5\u00d7\u00b0"

ALLOWLIST_FILENAMES = (".deslop-allowlist",)
PHRASES_FILENAMES = (".deslop-phrases",)

#: Per-line escape hatch for a line that genuinely needs another character.
TEXT_OK_MARKER = "text: ok"

DEFAULT_PHRASES = [
    "seamless",
    "seamlessly",
    "robust",
    "comprehensive",
    "leverage",
    "leverages",
    "delve",
    "utilize",
    "utilizes",
    "utilise",
    "streamline",
    "streamlines",
    "it's worth noting",
    "it is worth noting",
    "it is important to",
    "it's important to",
    "in summary",
    "in conclusion",
    "not only",
    "serves as",
    "showcases",
    "showcase",
    "underscores",
    "empower",
    "empowers",
    "unlock",
    "unlocks",
    "harness",
    "harnesses",
    "dive into",
    "deep dive",
    "let's",
    "essentially",
    "simply",
    "crucial",
    "vital",
    "pivotal",
    "you'll notice",
    "you will notice",
    "as we can see",
    "game-changer",
    "best-in-class",
    "cutting-edge",
    "effortless",
]

#: Flagged only when the partner phrase is on the same line.
PAIRED_PHRASES = {"not only": "but also"}

HISTORY_WORDS = (
    "used to",
    "previously",
    "the whole point",
    "this is why",
    "originally",
    "in the past",
    "before this",
    "earlier version",
)

BOT_TRAILER = re.compile(r"^\s*co-authored-by:.*(anthropic|claude|copilot|\[bot\]|bot@)", re.I)
GENERATED_WITH = re.compile(r"generated with", re.I)
ROBOT = "\U0001f916"
TICK = "\u2705"
CROSS = "\u274c"

STOPWORDS = {
    "the",
    "a",
    "an",
    "to",
    "of",
    "for",
    "and",
    "or",
    "is",
    "it",
    "this",
    "that",
    "in",
    "on",
    "we",
    "then",
    "so",
    "as",
    "at",
    "by",
    "be",
    "are",
    "with",
    "if",
}

#: Safe rewrites. Escapes, so this file stays pure ASCII and passes its own scan.
FIXES = {
    "\u00a0": " ",
    "\u202f": " ",
    "\u2007": " ",
    "\u2009": " ",
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2026": "...",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\u2060": "",
    "\ufeff": "",
    "\u00ad": "",
}


class Finding:
    """One reported problem."""

    def __init__(self, path, line, col, severity, code, message, excerpt=None, caret=None):
        """Record one problem, with enough context to point at it."""
        self.path = str(path)
        self.line = line
        self.col = col
        self.severity = severity
        self.code = code
        self.message = message
        self.excerpt = excerpt
        self.caret = caret

    def as_dict(self):
        """The finding as plain data, for the JSON output."""
        return {
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }

    def render(self):
        """One human-readable block, with the caret line when there is one."""
        head = f"{self.path}:{self.line}:{self.col}: {self.severity} [{self.code}] {self.message}"
        if self.excerpt is None:
            return head
        return f"{head}\n    {self.excerpt}\n    {self.caret}"


def load_allowlist(root):
    """Allowed non-ASCII characters, and the file they came from."""
    for name in ALLOWLIST_FILENAMES:
        candidate = root / name
        if candidate.is_file():
            chars = set()
            for raw in candidate.read_text(encoding="utf-8").splitlines():
                text = raw.split("#", 1)[0].strip()
                if not text:
                    continue
                if text.upper().startswith("U+"):
                    chars.add(chr(int(text[2:], 16)))
                else:
                    chars.update(text)
            chars.discard(" ")
            return chars, candidate
    return set(DEFAULT_ALLOWED), None


def load_phrases(root):
    """Register words to warn about, and the file they came from."""
    for name in PHRASES_FILENAMES:
        candidate = root / name
        if candidate.is_file():
            phrases = []
            for raw in candidate.read_text(encoding="utf-8").splitlines():
                text = raw.split("#", 1)[0].strip()
                if text:
                    phrases.append(text.lower())
            return phrases, candidate
    return list(DEFAULT_PHRASES), None


def iter_files(paths):
    """Every scannable text file under the given paths."""
    out = []
    for entry in paths:
        if entry.is_file():
            out.append(entry)
            continue
        for candidate in sorted(entry.rglob("*")):
            if not candidate.is_file() or candidate.suffix not in TEXT_SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in candidate.parts):
                continue
            out.append(candidate)
    return out


def check_characters(path, text, allowed):
    """Every character outside printable ASCII plus the allowlist."""
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if TEXT_OK_MARKER in line:
            continue
        for col, char in enumerate(line, start=1):
            if char == "\t" or (" " <= char <= "~") or char in allowed:
                continue
            try:
                name = unicodedata.name(char)
            except ValueError:
                name = "<unnamed control or private-use character>"
            caret = "".join("^" if index == col - 1 else " " for index in range(len(line)))
            findings.append(
                Finding(
                    path,
                    lineno,
                    col,
                    "FAIL",
                    "char",
                    f"U+{ord(char):04X} {name}",
                    excerpt=line.replace("\t", " "),
                    caret=caret,
                )
            )
    return findings


def python_prose(text):
    """(lineno, kind, text) for every comment and docstring in Python source."""
    pieces = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == token.COMMENT:
                pieces.append((tok.start[0], "comment", tok.string.lstrip("#").strip()))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return pieces
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=False)
        if doc:
            pieces.append((getattr(node.body[0], "lineno", 1), "docstring", doc))
    return pieces


def markdown_prose(text):
    """Markdown lines outside fenced code blocks.

    Fenced code is code, so the prose rules do not apply to it. A shell snippet
    full of semicolons is not a style problem.
    """
    pieces = []
    fenced = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced or line.startswith("    ") or line.startswith("\t"):
            continue
        pieces.append((lineno, "prose", line))
    return pieces


def prose_pieces(path, text):
    """The parts of a file that are prose rather than code."""
    if path.suffix in {".py", ".pyi"}:
        return python_prose(text)
    if path.suffix == ".md":
        return markdown_prose(text)
    if path.suffix in {".rst", ".txt", ".tex"}:
        return [(n, "prose", line) for n, line in enumerate(text.splitlines(), start=1)]
    return []


# The clause after the semicolon may start with markup rather than a letter, as
# in "**All** and **None** act once". That is still prose.
SEMICOLON_CLAUSE = re.compile(r"[A-Za-z]{2,}[^;\n]*;\s+[a-z*_`\[]")


def check_semicolons(path, pieces):
    """Semicolons joining two clauses, which the house rules ask to be sentences."""
    findings = []
    for lineno, kind, body in pieces:
        for offset, line in enumerate(body.splitlines()):
            if "http" in line or "://" in line:
                continue
            if SEMICOLON_CLAUSE.search(line):
                findings.append(
                    Finding(
                        path,
                        lineno + offset,
                        line.index(";") + 1,
                        "WARN",
                        "semicolon",
                        f"semicolon joins two clauses in a {kind}, use two sentences",
                    )
                )
    return findings


def check_phrases(path, pieces, phrases):
    """Register words and stock phrases, from the configured list."""
    findings = []
    for lineno, kind, body in pieces:
        for offset, line in enumerate(body.splitlines()):
            low = line.lower()
            for phrase in phrases:
                index = low.find(phrase)
                if index < 0:
                    continue
                partner = PAIRED_PHRASES.get(phrase)
                if partner and partner not in low:
                    continue
                findings.append(
                    Finding(
                        path, lineno + offset, index + 1, "WARN", "phrase", f"register word in a {kind}: {phrase!r}"
                    )
                )
    return findings


def check_rhetorical_questions(path, pieces):
    """Questions asked in a comment or docstring rather than answered."""
    findings = []
    for lineno, kind, body in pieces:
        if kind not in {"comment", "docstring"}:
            continue
        for offset, line in enumerate(body.splitlines()):
            stripped = line.strip()
            if "?" in stripped and len(stripped.split()) > 2:
                findings.append(
                    Finding(
                        path,
                        lineno + offset,
                        1,
                        "WARN",
                        "question",
                        f"rhetorical question in a {kind}: {stripped[:60]!r}",
                    )
                )
    return findings


def check_history_docstrings(path, pieces):
    """Long docstrings that narrate what the code used to do."""
    findings = []
    for lineno, kind, body in pieces:
        if kind != "docstring":
            continue
        lines = body.splitlines()
        if len(lines) <= 12:
            continue
        # Collapsed to one line first: a docstring wraps, and a phrase split
        # across a line break escapes a substring match.
        low = " ".join(body.split()).lower()
        hits = [word for word in HISTORY_WORDS if word in low]
        if hits:
            findings.append(
                Finding(
                    path,
                    lineno,
                    1,
                    "WARN",
                    "history",
                    f"docstring of {len(lines)} lines narrates history: {', '.join(hits)}",
                )
            )
    return findings


def check_restating_comments(path, text):
    """A comment whose content words all reappear in the line below it."""
    if path.suffix not in {".py", ".pyi"}:
        return []
    findings = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("#") or stripped.startswith("#!"):
            continue
        words = [w for w in re.findall(r"[a-z]{3,}", stripped.lower()) if w not in STOPWORDS]
        if len(words) < 2:
            continue
        following = next((lines[j] for j in range(index + 1, len(lines)) if lines[j].strip()), "")
        if not following or following.strip().startswith("#"):
            continue
        target = following.lower().replace("_", "")
        if all(word in target for word in words):
            findings.append(
                Finding(path, index + 1, 1, "WARN", "restate", f"comment restates the next line: {stripped[:60]!r}")
            )
    return findings


BOLD = re.compile(r"\*\*[^*]+\*\*")
EMOJI_BULLET = re.compile("^[-*+]\\s+[\U0001f300-\U0001faff\u2700-\u27bf\u2600-\u26ff]")


def check_markdown(path, text):
    """Decorative markdown: emoji bullets, tick tables, bold-heavy lines."""
    if path.suffix != ".md":
        return []
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if EMOJI_BULLET.match(stripped):
            findings.append(Finding(path, lineno, 1, "WARN", "md-emoji", "emoji bullet"))
        if stripped.startswith("|") and (TICK in stripped or CROSS in stripped):
            findings.append(Finding(path, lineno, 1, "WARN", "md-ticks", "tick or cross in a table cell"))
        bolds = BOLD.findall(stripped)
        if len(bolds) >= 3:
            findings.append(Finding(path, lineno, 1, "WARN", "md-bold", f"{len(bolds)} bold runs on one line"))
    return findings


def check_commit_messages(messages):
    """AI attribution in commit messages, which is always a FAIL."""
    findings = []
    for sha, body in messages:
        where = f"git:{sha}"
        for lineno, line in enumerate(body.splitlines(), start=1):
            if BOT_TRAILER.match(line):
                findings.append(
                    Finding(where, lineno, 1, "FAIL", "bot-trailer", f"AI attribution trailer: {line.strip()[:70]!r}")
                )
            if GENERATED_WITH.search(line):
                findings.append(
                    Finding(where, lineno, 1, "FAIL", "generated-with", f"generation notice: {line.strip()[:70]!r}")
                )
            if ROBOT in line:
                findings.append(
                    Finding(where, lineno, line.index(ROBOT) + 1, "FAIL", "robot", "robot emoji in a commit message")
                )
    return findings


def git_messages(range_spec):
    """(short sha, message) for the commits in range, or none if git is unavailable."""
    args = ["git", "log", "--format=%H%x00%B%x1e"]
    if range_spec:
        args.append(range_spec)
    try:
        out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    messages = []
    for chunk in out.split("\x1e"):
        if "\x00" not in chunk:
            continue
        sha, body = chunk.split("\x00", 1)
        messages.append((sha.strip()[:8], body))
    return messages


def apply_fixes(text):
    """Apply the safe character substitutions. Returns the text and a count."""
    count = 0
    for bad, good in FIXES.items():
        if bad in text:
            count += text.count(bad)
            text = text.replace(bad, good)
    return text, count


def scan_file(path, allowed, phrases):
    """Every finding in one file."""
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return [Finding(path, 1, 1, "WARN", "unreadable", "not readable as UTF-8 text")]
    pieces = prose_pieces(path, text)
    return [
        *check_characters(path, text, allowed),
        *check_semicolons(path, pieces),
        *check_phrases(path, pieces, phrases),
        *check_rhetorical_questions(path, pieces),
        *check_history_docstrings(path, pieces),
        *check_restating_comments(path, text),
        *check_markdown(path, text),
    ]


def main(argv=None):
    """Scan, report, and exit 1 if anything failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=["."])
    parser.add_argument("--root", type=Path, default=Path(), help="where to look for config files")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--fix", action="store_true", help="apply the safe character fixes in place")
    parser.add_argument("--no-git", action="store_true", help="skip commit messages")
    parser.add_argument("--git-range", default=None, help="restrict the commit scan, e.g. origin/main..HEAD")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    allowed, allow_src = load_allowlist(root)
    phrases, phrase_src = load_phrases(root)
    files = iter_files([Path(p) for p in args.paths])

    if args.fix:
        changed = 0
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            fixed, count = apply_fixes(text)
            if count:
                path.write_text(fixed, encoding="utf-8")
                changed += 1
                print(f"fixed {count} character(s) in {path}")
        print(f"--fix touched {changed} file(s). Dashes are never rewritten automatically.")
        return 0

    findings = []
    for path in files:
        findings.extend(scan_file(path, allowed, phrases))
    if not args.no_git:
        findings.extend(check_commit_messages(git_messages(args.git_range)))

    fails = [f for f in findings if f.severity == "FAIL"]
    warns = [f for f in findings if f.severity == "WARN"]

    if args.json:
        print(
            json.dumps(
                {
                    "fail": [f.as_dict() for f in fails],
                    "warn": [f.as_dict() for f in warns],
                    "counts": {"fail": len(fails), "warn": len(warns), "files": len(files)},
                },
                indent=2,
            )
        )
        return 1 if fails else 0

    allow_note = allow_src or "built-in (" + " ".join(sorted(allowed)) + ")"
    phrase_note = phrase_src or f"built-in ({len(phrases)} entries)"
    print(f"deslop: {len(files)} file(s) scanned")
    print(f"  allowlist: {allow_note}")
    print(f"  phrases:   {phrase_note}")

    for severity, group in (("FAIL", fails), ("WARN", warns)):
        if not group:
            continue
        print(f"\n{severity} ({len(group)})")
        for finding in group:
            print("  " + finding.render().replace("\n", "\n  "))
        per_file = {}
        for finding in group:
            per_file[finding.path] = per_file.get(finding.path, 0) + 1
        print("  -- per file: " + ", ".join(f"{k}: {v}" for k, v in sorted(per_file.items())))

    print(f"\n{len(fails)} FAIL, {len(warns)} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
