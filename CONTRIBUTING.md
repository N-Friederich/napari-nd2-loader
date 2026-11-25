# Contributing

Bug reports are the most useful thing you can send, especially with a file that
does not open. This plugin is tested against synthetic files, so real ones from
acquisition software I do not have are exactly what the test suite is missing.

## Development install

```bash
git clone https://github.com/N-Friederich/napari-nd2-loader.git
cd napari-nd2-loader
pip install -e ".[testing]"
```

That pulls napari, PyQt6 and the test tools. For JPEG2000-era files you also
need the decoder:

```bash
pip install -e ".[testing,legacy]"
```

## Running the tests

```bash
pytest
```

The suite is offscreen-safe and runs in about a minute.

Coverage is not on by default. Only one CI test cell measures it, and the other
eleven run exactly the command above, so the two match. Ask for it when you want it:

```bash
pytest --cov=napari_nd2_loader --cov-report=term-missing
```

That is the form that enforces the 92% floor, and the number to quote when a
change moves coverage.

On Linux, and in CI, set the offscreen platform explicitly:

```bash
QT_QPA_PLATFORM=offscreen pytest
```

The tests use stand-ins for napari's viewer rather than a real `napari.Viewer`.
That is not a stylistic choice: constructing napari's Qt viewer offscreen
segfaults inside PyOpenGL on macOS. `tests/_fakes.py` provides the viewer and
`nd2` surface the widget actually touches.

## Checking against real files

The committed suite drives stand-ins, which is what keeps it fast and hermetic.
`tests/test_real_files.py` is the other half: it opens actual `.nd2` files and
compares what the widget reports against `nd2` itself. It runs against the
public timelapse `scripts/download_samples.py` fetches into `.data/`, which CI
does in every cell, and against any files you point it at as well.

```bash
ND2_TEST_FILES=~/data/nd2 pytest tests/test_real_files.py
```

Files or directories, separated by `:` (or `,`). `ND2_MAX_LOAD_GIB` caps how much
a single test will pull into memory. Anything larger is skipped rather than
swapping the machine. Add `pip install -e ".[legacy]"` to include JPEG2000-era
files, which are skipped without the decoder.

No `.nd2` is committed and none should be. The files this was written against
are either private data or come from `nd2`'s own sample set, which carries no
licence statement anywhere and so cannot be redistributed.

## Running against a specific Qt binding

`qtpy` hides the differences between bindings until it does not, so it is worth
checking the one you care about. Install it and `qtpy` picks it up:

```bash
pip uninstall -y PyQt6 && pip install PySide6
QT_QPA_PLATFORM=offscreen pytest
```

CI runs PyQt6 everywhere, plus one PySide6 job. PySide6 matters because it is
what the napari bundle ships.

## Linting

The lint job runs `pre-commit run --all-files` and `npe2 validate napari-nd2-loader`,
so run `pre-commit` before pushing:

```bash
pre-commit install
pre-commit run --all-files
```

`pre-commit` runs the same ruff version as CI, pinned in both places, so a clean
commit means a clean lint job.

Ruff on its own is a subset of that:

```bash
ruff check .
ruff format --check .
```

It is useful while working, but it is not the gate. The hooks also fix line
endings, trailing whitespace and a missing or doubled newline at end of file --
which is exactly what broke the first lint run on CI, on a file ruff was
perfectly happy with. Hooks that rewrite a file report a failure the first time
and pass on the rerun. Commit what they changed.

## Before opening a pull request

- `pytest` passes, and `pytest --cov=napari_nd2_loader --cov-report=term-missing`
  shows coverage has not dropped.
- `pre-commit run --all-files` passes, with nothing left modified.
- A behaviour change comes with a test that fails without it.
- The README says what the code does. If you changed behaviour the README
  describes, change the README in the same commit.

Commit messages are written in the imperative and say why, not just what. A
subject line that names the change, then a body that gives the reason and what
was measured or ruled out.

## What I am unlikely to merge

- New file formats. This plugin reads ND2 and stops there. The bioio ecosystem
  exists for everything else.
- A dependency added for convenience. The short dependency list is a feature.
- Anything that loads pixel data without the user asking. Browsing a file reads
  metadata only, and that is deliberate.
