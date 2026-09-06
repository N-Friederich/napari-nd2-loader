# napari-nd2

[![CI](https://github.com/N-Friederich/napari-nd2/actions/workflows/ci.yml/badge.svg)](https://github.com/N-Friederich/napari-nd2/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/napari-nd2.svg)](https://pypi.org/project/napari-nd2/)
[![Python versions](https://img.shields.io/pypi/pyversions/napari-nd2.svg)](https://pypi.org/project/napari-nd2/)
[![License](https://img.shields.io/github/license/N-Friederich/napari-nd2)](https://github.com/N-Friederich/napari-nd2/blob/main/LICENSE)
[![codecov](https://codecov.io/gh/N-Friederich/napari-nd2/graph/badge.svg)](https://codecov.io/gh/N-Friederich/napari-nd2)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

A [napari](https://napari.org) plugin that reads Nikon `.nd2` files through a
dock widget. You open a file, the panel tells you what is in it before a pixel
is read, you tick the channels and positions you want and say how the data
should sit in memory, and **Update** makes the viewer match. Layers come in
pixel coordinates by default, so labels you draw line up with them, and one
control switches a whole load to micrometres and back. It reads through the
[`nd2`](https://pypi.org/project/nd2/) library.

![An ND2 file is dropped onto the napari canvas: its first position loads, without the two channels the acquisition recorded with no probe, and the ND2 Loader panel opens filled in for it. A second position is ticked, Update adds it, and the layers are shown in a grid, turned in 3D and switched from pixels to micrometres.](docs/demo.gif)

## Installation

```bash
pip install napari-nd2
```

Files written by the JPEG2000-era acquisition software need an extra decoder:

```bash
pip install "napari-nd2[legacy]"
```

Or straight from the repository:

```bash
pip install git+https://github.com/N-Friederich/napari-nd2.git
```

The runtime dependencies are `nd2`, `numpy`, `scipy`, `dask`, `psutil` and
`qtpy`, on top of napari. You also need a Qt binding, which normally arrives
with napari: `pip install "napari[all]"` gives you PyQt6.

If you have another ND2 reader installed as well, say ndevio or
napari-nikon-nd2, napari asks which one to use each time until you tick
"Remember this choice" in that dialog, or assign `.nd2` to **ND2 Reader**, this
plugin's name in that list, in napari's preferences under **Plugins**, in the
file-extension reader list.

## What it does

The panel reads a file's metadata first: channel names, positions, axis sizes,
dtype and voxel size, without touching the pixels. You choose which channels
and positions to load, and each position-channel pair becomes one image layer.
You choose how it is held: lazily through Dask, eagerly in RAM, or let
Auto decide, with the expected cost written out before you commit. Layers load
in pixel coordinates unless you ask for micrometres, and the voxel size is kept
on every layer either way, so you can switch a whole load between the two
later. And Update is a difference: layers you already have are kept, not
rebuilt.

## Quick start

### Drop a file

Drag a `.nd2` onto the canvas. The pixels arrive and the **ND2 Loader** dock
opens, filled in for that file. A drop loads a fixed default rather than a
remembered setting: the first position if there are several, the channels the
name rule keeps (see below), every timepoint and every Z slice, in pixel
coordinates. The panel a drop opens says **Pixels** even if the file you had
open before was in micrometres. Each file keeps its own setting, and going back
to that file's row shows micrometres again.

The panel lists every channel with the loaded ones ticked, and a notification
names the ones it left out. Tick what you want and press **Update**.

### Or open it from the panel

**Plugins → ND2 Loader (ND2 Reader)**. **Browse** reads a file and describes it
without loading anything, so you can adjust first and press **Update** for the
first load. Typing a path and pressing **Open**, or Return, loads its default
selection straight away, the same one a drop uses, and Update is then only
needed to change it.

The panel a drop opens and the one the Plugins menu opens are two different
docks, because napari keys them differently. Use one or the other rather than
both.

### Update

Update makes the viewer match what is ticked, and it does that as a
difference. Channels you untick are removed, channels you tick are added, and
channels already there are left alone: contrast limits, colormap, gamma,
opacity, blending, visibility, name and place in the layer list all survive.
Pressing it twice does nothing the second time, and the line under the button
says so before you press. Changing only the memory strategy swaps the data
inside the existing layers instead of rebuilding them.

Deleting a layer in napari's layer list does not untick anything. A tick means
"I want this channel", not "this channel is on screen", so the next Update
sees the pair as missing, loads it again, and says how many of the layers it
is adding had been removed outside the plugin. To get rid of a channel for
good, untick it and press Update.

Opening the same path again with Open, or dropping it again, gives you a
second row in the file list and a second group of layers with its own
selection. Browse on a path that is already open does not: it re-describes the
existing row.

## Widget reference

![The ND2 Loader panel with a file described: channel and position lists, memory strategy, coordinate units and resampling controls.](docs/screenshot-panel.png)

### Channels and positions

One image layer per ticked position-channel pair, named after the file, then
the position when there are several, then the channel: `stack_pos1_GFP`. When
a file gives several channels the same name, each gets its source index,
`Black [C0]` and `Black [C2]`. A name used once appears as the file wrote it,
and a channel with an empty name falls back to `ch0`, `ch1` and so on. The
index comes from the whole channel list, so loading a different subset never
renames anything.

Channels whose whole name is `blank` or `black`, in any case, and channels the
file lists with an empty name, start unticked. Both words are what acquisition
software writes for an optical configuration taken with no probe: Nikon's
NIS-Elements writes `Black`. The rule reads names and never pixels:
`Nonesuch`, `Blackout`, `Background` and `Empty` stay ticked, and a channel
really called `Black` that holds an image gets left out. If every channel reads
as blank, the rule has nothing to say and all of them stay ticked, by either
door. The three buttons, **All**, **None** and **Untick blank**, each act once,
when pressed.

A file with several positions starts with only the first one ticked. Positions
you tick become separate layers at the same origin. The plugin does not tile
them, napari's own grid mode does, from the viewer's button bar.

### Memory

*Auto (recommended)*, *Lazy (Dask)* or *Eager*, with a line under the radios
saying what will happen and what it should cost. Auto picks lazy for a file
with a time axis, and otherwise compares the estimated size of an eager load
of the selection with free memory and picks lazy above half of it. Two things
override that: asking for a resample makes Auto go eager, because only an
eager read can be resampled, and while a file's layers are already in the
viewer Auto repeats the answer it gave when they were loaded rather than
moving them between lazy and eager on every press. Forcing Eager does what it
says, after asking when the selection is not expected to fit. Forcing Lazy
does too, unless the file cannot be opened as a Dask array at all, in which
case the load asks whether to read it eagerly instead, and a lazy load whose
first read is large against free memory also asks first. Free memory is
re-read while the panel is open.

Every figure on that line is an estimate. It is computed from the shapes, the
dtype and the file's own chunking, not measured, and the true peak can be
higher: an eager build holds more than one copy of an array at its worst
moment, and the lazy figure counts the display planes napari caches for each
layer but not what napari holds once that cache starts evicting. Read the line
as the right order of magnitude for choosing between lazy and eager.

A Dask-backed layer stays lazy and per-slice in 2D. Switching napari to 3D
makes it pull the whole volume. What that costs is on the summary line before
anything is loaded, on the memory line too when Lazy is chosen explicitly, and
a warning line appears when it is large against the memory you have. There is no confirmation dialog, on purpose:
napari starts reading the moment the display mode changes, so a dialog raised
by a plugin would arrive after the read it claimed to warn about.

### Units

*Pixels* by default, or *Physical (µm)*. This decides how the next load
comes in. The **px | µm** control further down, under **Already-loaded
layers**, changes what is already in the viewer. The line under the radios
says what will happen, including that a file with an uncalibrated spatial axis
loads in pixels whichever radio is lit; Update says so and puts the radio back.

### Resampling

*Off*, *Isotropic voxels* or *Custom shape*, with one interpolation setting and
one result line.

*Isotropic voxels* interpolates the coarser spatial axes up until the voxels
are cubic. napari already displays anisotropic data correctly once the layers
are in micrometres, so this is for downstream tools that need an isotropic array, and it can
make the data much larger: 2 µm Z steps with 0.1 µm pixels grow twentyfold
along Z, which is why the factor and the resulting size are shown first. It
needs a voxel size on every spatial axis involved and is skipped otherwise.
*Custom shape* resizes to explicit Z, Y and X targets, keeping the aspect
ratio if you leave that box ticked.

Resampling only applies to eager loads. Under an explicit **Lazy** the
controls are greyed out, because a lazy load hands the raw per-channel array to
napari and resamples nothing. Under **Auto** they stay live even while Auto is
resolving lazy, because asking for a resample is how you tell Auto that this
load has to be eager.

## Coordinates and annotations

![A loaded four-position stack in 3D and in micrometres, with the coordinate control lit for µm and the state line naming the group.](docs/screenshot-loaded.png)

Nikon files carry a physical voxel size. Handing it to napari as `scale=` gives
you correct micrometre rulers, but it also rescales the layer, and a Labels
layer drawn at scale `(1, 1, 1)` no longer sits on it. The **Units** choice
picks one or the other. In pixels, the default, layers load at scale
`(1, 1, 1)`, labels and segmentations drawn at scale 1 sit on the same grid,
and napari's rulers read pixels. In micrometres, layers load at the physical
scale and rulers and measurements are right.

Either way the voxel size is kept on every layer as
`layer.metadata['physical_scale']`, a tuple with one entry per layer axis. An
entry is `None` where the file has no calibration for that axis, which can be
Z on a stack whose step the software never recorded and is always the case for
a time axis. It is `None` rather than `1.0` so that code reading it can tell an uncalibrated
axis from a real one-micrometre step. If you script against this, handle
`None`. Whether an axis counts as calibrated comes from the file's own
`axesCalibrated` flag, not from its voxel size, because `nd2` reports 1.0 for
an uncalibrated axis and 1.0 is also an ordinary real step.

The setting belongs to the viewer it was changed in, so two viewers keep their
own, and nothing is written to disk, so a new session starts from the default.

A coordinate change applies to a whole load group or to none of it. Every
layer a file row has produced, across all of its Update presses, belongs to
that row's group, a second row for the same path is a second group, and the
**px | µm** control acts on the group the selected layer belongs to, or on the
most recent group when nothing is selected. Both routes check every layer of the group
first. If one cannot take the change, none of them does, the message names
that layer, and the control goes back to what the layers really are in. This
matters because a file with no Z calibration would otherwise load at
`(1, 0.5, 0.5)`, one axis in pixels and the rest in micrometres, which is wrong
geometry the moment the view is 3D. Such a file stays in pixels, and the panel
says which axis is missing.

Which mode a group is in is read from what was recorded when the scale was
applied, not from the numbers on the layer, because a file calibrated at
exactly 1.0 µm has a micrometre scale identical to its pixel scale. A
`layer.scale` you change yourself shows up as "changed by hand" and is left out
of the unit labelling. Switching also sets `layer.units`, micrometres on the
calibrated spatial axes and pixels elsewhere, so napari's scale bar reads the
right unit. On napari 0.7 the plugin sets the viewer's scale-bar unit as well,
because that version reads nothing else. And it keeps the sliders on the plane
you were looking at, which napari would otherwise move because it keeps the
world position rather than the plane index, and it has napari slice that plane
again under the new units, because napari on its own re-slices a units change
under the units it last sliced with, which shows an empty slice in the micron
direction and plane 0 in the pixel direction.

### Annotations

The plugin never modifies a layer it did not load. Labels, Points, Shapes,
Tracks, Vectors and Surface layers keep their coordinates in their own data
space, and nothing on such a layer records which image it was drawn on, so with
several positions loaded there is no way to know which image a mask belongs
to. While any annotation layer is in the viewer, a line above the **px | µm**
control says how many there are and that they will not be transformed with the
ND2 images. Neither direction is safe: an annotation drawn while the image was
in micrometres keeps the scale it was created with, so putting the image back
in pixels moves it out from under the annotation just as the other direction
does.

### If the file changes underneath

An ND2 is read in stages, metadata first and pixels later, and a lazy layer
reopens the file for every new plane. The file is stamped when it is read, by
device, inode, length and modification time, and checked before every later
read. Every block a lazy layer pulls is checked as it comes back, before it is
handed to napari. A changed file is refused with a message naming it. This matters because `nd2` answers a frame it cannot reach
with a correctly shaped array of zeros and no error, so a file truncated under
a live layer would otherwise show up as a black image.

It is practical change detection, not proof that the bytes are unchanged.
Restoring a file's length and modification time after editing defeats it, and
an overwrite of frames in place is caught only by the modification time, so
putting that back defeats it too.

## Limitations

- **Opening from a script needs the plugin named.** On napari 0.7 the default
  `viewer.open(path)` uses `plugin='napari'`, which is not a reader for `.nd2`
  and raises before any plugin runs. Name the plugin:

  ```python
  layers = viewer.open("stack.nd2", plugin="napari-nd2")
  ```

  `plugin=None` lets napari choose, which depends on the session's reader
  preferences and on what else is installed, so it does not guarantee this
  plugin runs. There is also a headless path that needs no viewer and no Qt:

  ```python
  import npe2
  npe2.PluginManager.instance().discover()
  layers = npe2.read(["stack.nd2"], plugin_name="napari-nd2", stack=False)
  ```

  It returns `(data, metadata, "image")` tuples carrying the pixel data, using
  the drop defaults: `data` is a Dask array when Auto resolves lazy, which is
  any file with a time axis or an eager estimate above half of free memory, and
  a NumPy array otherwise. It offers none of the panel's choices: no channels,
  no positions, no resampling, no memory strategy, no units.
- **An eager load blocks the window.** Reading happens on the Qt main thread,
  so napari is unresponsive while a large file is read into RAM, with no
  progress bar and no cancel.
- **A lazy load is not free while it runs, and does not stay empty.** napari
  draws the first slice of each layer as it inserts it, on the same thread, and
  keeps those decoded planes in its own cache until it evicts them. The layers
  themselves hold little.
- **Axis names are not on the sliders before napari 0.9.** Every layer carries
  `axis_labels`, `('Z', 'Y', 'X')` for a volume and `('T', 'Z', 'Y', 'X')` for
  a timelapse, but napari 0.7 and 0.8 do not copy them to
  `viewer.dims.axis_labels`, so the sliders show one negative index per axis.
  napari 0.9 shows the names. The labels are on the layers either way, as
  `viewer.layers[0].axis_labels`.
- **Update cannot see an array written into.** Assigning `layer.data = processed`
  puts a different object in the layer, and Update then refuses to overwrite or
  delete that layer and says so. `layer.data[...] = processed` keeps the same
  object and looks exactly like the array the plugin loaded, so unticking that
  channel deletes it and a resample or memory change writes over it, both
  without a word. Assign a new array rather than writing into the old one.
  `layer.data.resize(..., refcheck=False)` also keeps the object while changing
  its dimensionality. The plugin cannot see the resize, but before moving
  anything it checks that every layer of a group still has the number of
  dimensions it claims, and refuses the whole group by name if one does not.
- **The blank-channel rule reads names, not pixels.** A channel named `blank` or
  `black` is unticked even if it has signal, and a channel full of zeros is kept
  if its name looks ordinary.
- **Isotropic resampling can make the data much larger**, and only works when
  the file carries a voxel size for every spatial axis involved. It is off by
  default.
- **The committed tests are mostly synthetic.** They drive stand-ins that cover
  the axis layouts, the degenerate cases and RGB. No real `.nd2` is committed.
  A real-file suite runs against one public timelapse once
  `scripts/download_samples.py` has fetched it, which CI does in every cell,
  and against any files you name in `ND2_TEST_FILES` (see CONTRIBUTING), but
  what that part checks depends on what you have.
- **Developed on macOS.** CI runs Linux, macOS and Windows.

## Planned

Ideas under consideration, not commitments:

- Switching a whole group between pixels and micrometres in one coordinated
  update. Today the **px | µm** control rescales the layers one at a time and
  napari slices each of them again as it goes, which adds up on a T × P × C × Z
  stack with many layers.

## Scope

This is a single-purpose reader: load what you need from an ND2 and get layers
that line up with pixel-space labels. For other formats there are napari
readers built on [bioio](https://github.com/bioio-devs/bioio), such as
[ndevio](https://github.com/ndev-kit/ndevio).

## Compatibility

Python 3.11, 3.12 or 3.13, and napari 0.7.0 or newer. The plugin relies on
napari to tile oversized 2D textures, which arrived in 0.7.0. A Qt binding is
required, and `pip install "napari[all]"` installs PyQt6.

### Tested against

Each row is one environment in which the full suite was run from the built
wheel and passed, on the date given. The code has moved since the earlier
rows, and CI covers the same range on every push.

| Python | napari | Qt binding | Last run | Notes |
|--------|--------|------------|----------|-------|
| 3.11 | 0.7.0 | PyQt6 | 2026-08-17 | |
| 3.11 | 0.8.0 | PyQt6 | 2026-08-17 | |
| 3.12 | 0.8.0 | PyQt6 | 2026-08-28 | |
| 3.12 | 0.8.0 | PySide6 | 2026-08-17 | |
| 3.12 | 0.8.0 | PyQt5 | 2026-08-17 | |
| 3.13 | 0.8.0 | PyQt6 | 2026-08-17 | |
| 3.12 | 0.9.0 | PyQt6 | 2026-08-28 | macOS only so far |

Also exercised at the declared dependency floors (nd2 0.9.0, numpy 1.24.2,
scipy 1.14.0, dask 2021.10.0, psutil 5.9.0, qtpy 2.4.0) and against nd2 up to
0.11.3.

## Development

```bash
pip install -e ".[testing]"
pytest
ruff check .
```

To run the suite against a specific Qt binding, install it and let `qtpy` find
it:

```bash
pip uninstall -y PyQt6 && pip install PySide6
QT_QPA_PLATFORM=offscreen pytest
```

## Citing

If this plugin is useful in work you publish, please cite it. The canonical
metadata is in [CITATION.cff](CITATION.cff), which GitHub's "Cite this
repository" button reads.

```bibtex
@software{friederich_napari_nd2,
  author  = {Friederich, Nils and Kohle, Philip and Wellhäusser, Mona and
             Hilbert, Lennart and Mikut, Ralf},
  title   = {napari-nd2},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/N-Friederich/napari-nd2}
}
```

A concept DOI, one identifier that always resolves to the newest version, will
be added here and to `CITATION.cff` once the first release is archived on
Zenodo.

## Acknowledgements

N. Friederich is funded through the graduate school "Helmholtz Information &
Data Science School for Health (HIDSS4Health)".

Built on [`nd2`](https://github.com/tlambert03/nd2) by Talley Lambert.

The recording and both screenshots are made from one stack of Lennart
Hilbert's Zenodo record [Analysis of antibody signal loss for elongating RNA
polymerase II upon transcription
inhibition](https://zenodo.org/records/5229988),
[10.5281/zenodo.5229988](https://doi.org/10.5281/zenodo.5229988), used and
adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). What
was changed is listed in [docs/SAMPLE_DATA.md](docs/SAMPLE_DATA.md), with the
citation for the data itself. The real-file tests use `header_test1.nd2` by
Jonas Dorn, CC BY 4.0, described there too.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
