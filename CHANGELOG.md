# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Zenodo DOI and napari hub badges in the README, and the DOI in `CITATION.cff`.

## [0.1.0] - 2026-11-26

First release (renamed from `napari-nd2` to `napari-nd2-loader` / `napari_nd2_loader`
with panel title **ND2 Loader** prior to publication to avoid colliding with the
existing `napari-nd2` package on PyPI).

napari-nd2-loader reads Nikon `.nd2` files, both when you drag a file onto napari and
through the **ND2 Loader** dock panel.

Dropping a file onto the canvas loads a fixed default: the first position, in
pixel coordinates, leaving out unnamed channels and channels whose whole name
reads `blank` or `black`, with every timepoint and every Z slice. Only the
selected position is read from disk (channels within an interleaved frame are
filtered so only the selected channels are kept in memory). The **ND2 Loader**
panel opens filled in for that file so you can add positions or change units
without rebuilding what is already loaded.

From the panel, **Browse...** reads a file's metadata before touching a pixel:
size, bit depth, pixel and Z spacing, objective and acquisition date when
recorded, and channel and position names. Tick the channels and positions you
want, pick memory and units, and press **Load** (the button becomes **Update**
once layers from that file are in the viewer).

- **Composites, wavelength colours, and shared sampled contrast by default.**
  Each position's channels stack as an additive composite over an opaque bottom
  layer so separate positions never bleed into each other. Channels get display
  colours from their emission wavelength (blue, cyan, green, magenta, with
  collisions shifted to yellow or cyan), while transmitted light and
  single-channel files stay gray. Scalar channels start with contrast limits
  at the 1st and 99.5th percentile of sampled frames (first, middle, and last
  timepoint, middle Z, every 4th row and column) while their contrast slider
  range spans the full dtype range; positions of the same channel loaded
  together share pooled limits, and adding a later position copies that
  channel's current viewer limits. RGB layers stay unstretched, in-memory arrays
  sample with no extra disk reads, and virtual stacks share sampled frame reads
  across channels. Any blending, colour, or contrast you change by hand is kept,
  including across in-place memory or resize reloads.
- **Position names and acquisition metadata.** Position names from
  NIS-Elements' `XYPosLoop` appear in the panel, layer names, and state line
  with the 0-based index first (`pos0 · A1`, or `pos0` alone when unnamed; long
  names elide only the name so `pos0` stays readable). Every loaded layer
  records per-channel acquisition facts (excitation and emission wavelength,
  objective, magnification and its `magnification_source`, numerical aperture,
  immersion refractive index, zoom, modality) and Nikon `text_info`
  (description, date, capture settings) under
  `layer.metadata["napari_nd2_loader"]["acquisition"]`, and the panel shows
  objective and acquisition date in **What is in it**.
- **Automatic multi-position gallery.** Loading more than one position turns on
  napari's grid mode with one position per tile and refits the camera on Load
  and Update (never when you toggle napari's grid button). When a gallery stops
  being possible, the plugin restores the grid stride and shape it found
  beforehand, and re-applies its gallery stride when a gallery becomes possible
  again while the grid is off or still holds the plugin's values. A grid you
  configure by hand is left alone with a one-time notice in the state line,
  turning the grid off returns control to the plugin on the next Load or Update,
  and a loop guard protects the viewer against unexpected grid event feedback.
- **Update applies only the difference.** Unticked channels are removed, newly
  ticked channels are added, and existing layers keep their contrast limits,
  colormap, gamma, opacity, blending, visibility, name, and layer-list order.
- **Per-file units, memory, and resize.** Layers load in **Pixels** by default
  so drawn masks and labels line up pixel for pixel, while keeping the file's
  physical voxel size on every layer. Switching a calibrated file's **Units**
  radio to **Calibrated (µm)** and pressing **Update** rescales its loaded
  layers in place and refits the camera (no disk reads for in-memory layers;
  virtual stacks keep the same Dask layer while napari re-slices the displayed
  2D plane or renders the displayed 3D volume). Memory, Units, and Resize reset
  to session defaults when opening another file; typing a path and pressing
  **Open** on an empty panel keeps any radios ticked beforehand.
- **Explicit memory choice.** Choose **Automatic**, **Use virtual stack**
  (Dask), or **Load into memory** (NumPy), with estimated memory cost in MB or
  GB shown before you commit. Automatic picks a virtual stack for timelapses or
  when the selection exceeds half of free RAM.
- **Collapsed resize controls.** **Advanced: resize the image** stays tucked
  away by default (Off, Isotropic, or Custom size) because **Calibrated (µm)**
  already displays true Z spacing in 2D and 3D without resampling.
- **Ownership by object identity and change detection.** Layers belong to a
  file row by array identity, so renaming, reordering, or duplicating a layer
  never confuses groups, and drawn layers are never modified. A file modified or
  truncated on disk is refused rather than silently returning black frames.
- **New files stay in view.** If a newly loaded file falls outside the current
  slider position on an axis, that slider moves into the file's range and the
  panel says so.

Requires Python 3.11+, napari 0.7.0+, and a Qt binding (PyQt6 or PySide6).

[Unreleased]: https://github.com/N-Friederich/napari-nd2-loader/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/N-Friederich/napari-nd2-loader/releases/tag/v0.1.0
