# napari-nd2-loader

[![CI](https://github.com/N-Friederich/napari-nd2-loader/actions/workflows/ci.yml/badge.svg)](https://github.com/N-Friederich/napari-nd2-loader/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/napari-nd2-loader.svg)](https://pypi.org/project/napari-nd2-loader/)
[![Python versions](https://img.shields.io/pypi/pyversions/napari-nd2-loader.svg)](https://pypi.org/project/napari-nd2-loader/)
[![License](https://img.shields.io/github/license/N-Friederich/napari-nd2-loader)](https://github.com/N-Friederich/napari-nd2-loader/blob/main/LICENSE)
[![codecov](https://codecov.io/gh/N-Friederich/napari-nd2-loader/graph/badge.svg)](https://codecov.io/gh/N-Friederich/napari-nd2-loader)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-nd2-loader)](https://napari-hub.org/plugins/napari-nd2-loader)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24570237.svg)](https://doi.org/10.5281/zenodo.24570237)

A [napari](https://napari.org) plugin for Nikon `.nd2` microscopy files, built
on [`nd2`](https://pypi.org/project/nd2/). Inspect channels, positions, spacing,
and memory cost before reading pixels, load in pixel coordinates for accurate
drawing, and switch any calibrated file to micrometres later without rebuilding
its layers.

*Not the [`napari-nd2`](https://pypi.org/project/napari-nd2/) package on PyPI
(Georgeos Hardo, BSD-3-Clause, 0.1.1), which is a separate lazy-only `.nd2`
reader.*

![Demo of napari-nd2-loader: an ND2 stack is dragged onto the napari canvas so its first position loads in wavelength colours with sampled contrast limits and without its two blank channels, and the ND2 Loader panel opens filled in with size, pixel size, objective, and date. A second position (pos1) is ticked and Update adds it into an automatic side-by-side gallery sharing the same channel contrast limits. Units is switched to Calibrated (µm) and Update rescales the same layers in place with the scale bar switching to µm. Finally the viewer switches to 3D, scrolls out slightly, and tilts both stacks to show their true Z proportions.](docs/demo.gif)

## Installation

```bash
pip install napari-nd2-loader
```

Older JPEG2000-compressed `.nd2` files need the legacy decoder extra:

```bash
pip install "napari-nd2-loader[legacy]"
```

You also need napari with a Qt backend, for example `pip install "napari[all]"`
(which installs PyQt6).

If both `napari-nd2` and `napari-nd2-loader` (or another `.nd2` reader) are
installed in the same environment, napari prompts you to choose a reader when
opening an `.nd2` file or uses whichever reader is saved in your preferences.
Select **ND2 Loader** in napari's reader dialog and tick "Remember this
choice", or assign `.nd2` to **ND2 Loader** under **Preferences -> Plugins**.

## Quick start: drop a file

Drag any `.nd2` file onto the napari canvas. napari-nd2-loader loads a fast, safe
default:

- the **first position** only, if the file has several,
- every **fluorescent or brightfield channel**, skipping channels whose whole
  name is `blank` or `black` (case-insensitive) and unnamed channels (unless
  every channel matches), checked by name only, never by pixel values,
- every timepoint and Z slice, in **pixel coordinates** so drawn masks line up.

Only the selected position is read from disk (channels within a frame are
interleaved in `.nd2` files, so only the selected channels are kept in memory).
The **ND2 Loader** panel opens on the right already filled in for that file.
Tick additional channels or positions and press **Update** to add them without
rebuilding what is already on screen.

To inspect a file before loading any pixels, open **Plugins -> ND2 Loader**,
click **Browse...**, pick your channels, positions, memory mode, and units, and
press **Load** (the button changes to **Update** once layers from that file are
loaded). Typing a path and pressing **Open** loads immediately (preserving any
radios you ticked on an empty panel, or resetting to session defaults when
switching from another open file).

## The panel at a glance

![The ND2 Loader panel showing a multi-position ND2 file with size, pixel size, objective, acquisition date, channels, positions, memory strategy, coordinate units, and the collapsed resize section.](docs/screenshot-panel.png)

- **File facts ("What is in it")**: Shows image dimensions, bit depth, pixel and
  Z spacing, plus the objective and acquisition date whenever the file records
  them. Every loaded layer also keeps acquisition facts under
  `layer.metadata["napari_nd2_loader"]["acquisition"]` (per-channel excitation
  and emission wavelengths, objective name, magnification and its
  `magnification_source` (`"file"` when read from the file's numeric field or
  `"objective name"` when `nd2` parsed it from the objective label), numerical
  aperture, immersion refractive index, zoom, modality, and Nikon's `text_info`
  description, date, and capture settings).
- **Channels and positions**: One napari image layer per ticked position-channel
  pair. Position labels always keep the 0-based index first (`pos0 · A1` when
  the file's XY-position loop names it, or `pos0` alone when unnamed; long names
  elide only the name so `pos0` stays readable), and named positions appear in
  the panel, layer names (`stack_pos0 · A1_mCherry` when named; unnamed
  multi-position loads use `stack_pos1_mCherry` and unnamed drops omit `pos0`),
  and state line. Use **All**, **None**, and **Untick Black** for quick
  selection.
- **Display defaults**: Each position's channels stack as an additive composite
  over an opaque bottom layer so positions never sum together. Display colours
  follow emission wavelength (blue <= 470 nm, cyan 471-500 nm, green 501-545 nm,
  magenta > 545 nm, with collisions shifted to yellow or cyan, and transmitted
  light kept gray). Scalar channels start with contrast limits set to the 1st
  and 99.5th percentiles of sampled frames (first, middle, and last timepoint,
  middle Z, every 4th row and column) while their contrast slider range spans
  the full dtype range; positions of the same channel loaded together share
  pooled limits, and adding a later position copies that channel's current
  viewer limits. RGB images keep their true colours with no stretch; in-memory
  layers sample what is already in RAM and virtual stacks read only those
  sampled frames once per frame across channels. Loading more than one position
  automatically opens napari's grid gallery with one position per tile and
  refits the camera. Blending or colour changes you make by hand are preserved,
  and a grid you configure by hand stays yours with a one-time notice in the
  state line; turning napari's grid off returns grid control to the plugin on
  the next **Load** or **Update** (a gallery turned off by hand stays off until
  you toggle napari's grid button or apply a **Load** / **Update**).
- **Load / Update**: Update applies only the difference. Newly ticked channels
  are added, unticked ones are removed, and existing layers keep their contrast,
  colormap, gamma, opacity, visibility, and order.
- **Per-file controls**: **Memory**, **Units**, and **Resize** are per-file
  choices; opening or dropping another file resets them to session defaults so
  settings from one file never carry over silently to the next.
- **Advanced: resize the image**: Collapsed by default. You do not need to
  resample just to view true 3D proportions because **Calibrated (µm)** already
  applies the physical Z spacing. Open it only when a downstream tool needs an
  **Isotropic** or **Custom size** pixel array (in-memory loads only).

## Units and micrometres (µm)

![Two positions of a multi-channel ND2 stack displayed side by side in 3D with Calibrated (µm) units active and the scale bar reading in µm.](docs/screenshot-loaded.png)

Microscopy files carry a physical voxel size in micrometres, while masks and
labels in napari default to pixel coordinates (scale 1). Choosing **Units**
controls this per file:

- **Pixels** (default): layers load at scale 1 so Labels, Points, and Shapes
  drawn in napari sit directly on the image grid.
- **Calibrated (µm)**: layers use the file's physical voxel size so napari's
  scale bar, measurements, and 3D Z proportions are in micrometres.

Switch a loaded file's **Units** radio and press **Update** to rescale its
layers in place and refit the camera: **in-memory layers rescale with no disk
reads**, and **virtual stacks keep the same Dask layer without rebuilding it**
while napari re-slices the displayed 2D plane (or renders the displayed 3D
volume when in 3D). If a file lacks calibration on a spatial axis (such as an
uncalibrated Z step), Update keeps it in pixels and tells you why.

**Drawn layers do not rescale with images.** If you have Labels, Points, Shapes,
Tracks, Vectors, or Surface layers in the viewer, the panel warns you that they
stay in their own coordinates when you change units. Note also that napari's
bottom status bar displays world coordinates without a unit suffix (integers on
napari 0.7-0.8; integers in Pixels and decimals in µm on napari 0.9+).

## Memory and virtual stacks

Like Fiji's Bio-Formats virtual stack option, **Memory** lets you decide how
much data sits in RAM:

- **Automatic** (default): uses a virtual stack (Dask) for timelapses or when
  the selected data exceeds half of free RAM, and loads into memory (NumPy) for
  smaller stacks.
- **Use virtual stack**: reads slices from disk on demand (fast to open, low
  idle RAM). Switching napari to **3D** pulls the whole volume at once, so the
  panel shows the estimated 3D cost beforehand.
- **Load into memory**: reads the selection into NumPy arrays, asking for
  confirmation first when **Load** exceeds free RAM (or when an **Update**
  exceeds half of free RAM).

The summary line shows the estimated size in MB or GB before you press **Load**
or **Update**. Full details on coordinates, change detection, memory estimates,
and scripting are in [docs/DETAILS.md](docs/DETAILS.md).

## How it compares

| Plugin | Formats | Licence | Interactive dock panel | Memory & loading | Display & coordinates |
|---|---|---|---|---|---|
| **napari-nd2-loader** (this plugin) | `.nd2` only | Apache-2.0 | Yes (**ND2 Loader**): channel/position/memory/units/resize selection, objective/date inspection, and incremental **Update** | Automatic (Dask virtual stack or NumPy in memory) against free RAM; position-scoped reads | Wavelength composites, shared per-channel contrast limits, position names from file, automatic multi-position gallery, per-file Pixels / µm toggle, acquisition metadata with magnification provenance |
| [`napari-nd2`](https://pypi.org/project/napari-nd2/) (Georgeos Hardo, 0.1.1) | `.nd2` only | BSD-3-Clause | No (reader only; no panel and no choice of channels, positions, or memory before loading) | Lazy-only reader; opens every position at once as one slider | Calibrated Z/Y/X in µm and T in s; canvas caption with position name and time; contrast from sampled frames; channel colours from file |
| [`bioio`](https://github.com/bioio-devs/bioio) / [`ndevio`](https://github.com/ndev-kit/ndevio) | Multi-format (`.nd2` via `bioio-nd2`, OME-TIFF, CZI, LIF, etc.) | BSD-3-Clause (core and `bioio-nd2`; some format extras GPL-3) | `bioio` is a Python library; `ndevio` provides multi-scene selection and reader-installer widgets without `.nd2`-specific channel/memory/units/resize pre-load controls | General-purpose bioimage readers | Format-agnostic layer loading |

## Good to know & limitations

- **Deleting a layer does not untick its channel.** Untick the channel in the
  panel and press **Update** to remove it permanently; otherwise the next
  **Update** reloads the missing layer.
- **Drawn or foreign layers pause the gallery.** Adding a **Labels**, **Points**,
  or other non-ND2 layer turns the automatic multi-position gallery off until
  that layer is removed (so masks are never tiled alongside unrelated positions).
- **Opening the same path twice creates a second group.** Dropping a file again
  or clicking **Open** creates a second independent row and layer group;
  **Browse...** switches back to an already-open unchanged row.
- **Keep one ND2 Loader dock open** per viewer rather than opening two side by
  side.
- **In-memory loads block the UI** while pixels are read (no progress bar or
  cancel button yet).
- **Virtual stacks still cache displayed slices** in napari, and switching to 3D
  loads the full volume.
- **Blank-channel filtering checks names only**, never pixel values. A channel
  named `Black` with real signal starts unticked, and an empty channel with a
  probe name stays ticked.
- **3D light-theme blending**: in 3D with napari's light theme, an additive
  channel over an empty or background-clipped base layer vanishes completely
  (not visible against the light canvas, which is napari's own 3D additive
  blending behaviour).
- **Axis names on sliders** appear on napari 0.9+ (napari 0.7 and 0.8 show
  numeric indices, though `layer.axis_labels` is set on every version).
- **Scripting**: napari's `viewer.open(path)` defaults to `plugin="napari"`, so
  pass `viewer.open("stack.nd2", plugin="napari-nd2-loader")` explicitly (see
  [docs/DETAILS.md](docs/DETAILS.md) for headless `npe2.read` usage and
  in-place array caveats).
- **Multi-file stacking** (Shift-drop) is refused with a message because two
  ND2s can differ in channels or calibration. Open them separately instead.

## Compatibility and tested versions

Requires Python 3.11+ and napari 0.7.0+ with PyQt6 or PySide6. The table below
separates what has been run locally from the GitHub Actions CI matrix (which
runs on pushes to `main` and pull requests):

| napari | Python | Qt binding | Verification status |
|---|---|---|---|
| 0.7.0 (floor) | 3.11-3.13 (local & CI) | PyQt6 | Full wheel unit suite + real-window GUI tests verified locally on macOS (2026-11-25); pinned in CI (Linux) |
| 0.8.0 | 3.12 | PyQt6 | Full wheel unit suite + GUI grid checks verified locally on macOS (2026-11-25); pinned in CI (Linux) |
| 0.9.0 | 3.12 | PyQt6 | Full wheel unit suite + GUI grid checks verified locally on macOS (2026-11-25); pinned in CI (Linux) |
| 0.10.0 | 3.11-3.13 (local); 3.12 (CI) | PyQt6, PySide6 (3.12) | Full wheel unit suite, coverage check, + real-window GUI tests verified locally on macOS (2026-11-25); pinned in CI (Linux) |
| latest | 3.11-3.14 (Linux); 3.13 (macOS, Windows) | PyQt6, PySide6 (Linux) | Configured in CI matrix (`ci.yml`), plus Linux Xvfb real-display drop test |

## Development

```bash
pip install -e ".[testing]"
pytest
pre-commit run --all-files
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for real-file tests (`ND2_TEST_FILES`),
PySide6 testing, and [docs/GUI_SMOKE_TEST.md](docs/GUI_SMOKE_TEST.md) for the
manual real-window checklist.

## Citing

If napari-nd2-loader is useful in published work, please cite it using
[CITATION.cff](CITATION.cff):

```bibtex
@software{friederich_napari_nd2_loader,
  author  = {Friederich, Nils and Kohle, Philip and Wellhäusser, Mona and
             Hilbert, Lennart and Mikut, Ralf},
  title   = {napari-nd2-loader},
  year    = {2026},
  version = {0.1.0},
  doi     = {10.5281/zenodo.24570237},
  url     = {https://github.com/N-Friederich/napari-nd2-loader}
}
```

## Acknowledgements

N. Friederich is funded through the graduate school "Helmholtz Information &
Data Science School for Health (HIDSS4Health)". Built on
[`nd2`](https://github.com/tlambert03/nd2) by Talley Lambert.

The demo recording and screenshots use one stack from Lennart Hilbert's Zenodo
dataset [Analysis of antibody signal loss for elongating RNA polymerase II upon
transcription inhibition](https://zenodo.org/records/5229988)
([10.5281/zenodo.5229988](https://doi.org/10.5281/zenodo.5229988)), adapted under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Real-file tests also
use `header_test1.nd2` by Jonas Dorn (CC BY 4.0). Full provenance and derivation
notes are in [docs/SAMPLE_DATA.md](docs/SAMPLE_DATA.md).

## License

Apache License, Version 2.0. See [LICENSE](LICENSE).
