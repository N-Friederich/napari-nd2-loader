# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - unreleased

First release.

napari-nd2 reads Nikon `.nd2` files, as a reader napari calls for you and as an
**ND2 Loader** dock widget you drive yourself.

Dropping a file on the canvas loads a fixed default: the first position, in
pixel coordinates, without the channels whose whole name reads blank or black,
every timepoint and every Z slice. The widget opens filled in for that file, so
the rest of the choice costs no second read.

From the panel, a file is described from its metadata before a pixel is read:
axis sizes, dtype, voxel size, and the channel and position names. You tick the
channels and positions you want, say how the data should sit in memory, and
**Update** makes the viewer match.

- One image layer per ticked position-channel pair, named after the file, the
  position and the channel, with a source index added when a file gives two
  channels the same name.
- **Update is a difference.** Channels you untick are removed, channels you tick
  are added, and layers already present are left alone with their contrast
  limits, colormap, gamma, opacity, blending, visibility and place in the layer
  list. Pressing it twice does nothing the second time, and the line under the
  button says what it will do before you press it.
- **Memory is an explicit choice** of Auto, Lazy (Dask) or Eager, with the
  estimated cost of the selection written out beside the radios. Auto picks lazy
  for a file with a time axis, and otherwise compares an eager load against free
  memory.
- **Pixel coordinates by default**, so labels drawn on a layer line up with it,
  with the file's voxel size kept on every layer either way. One control moves a
  whole load to micrometres and back, per file, and the mode is recorded rather
  than guessed from the numbers.
- **Isotropic and manual resampling** on load, with the achieved spacing
  reported rather than the requested one, and a warning before an interpolation
  that would make the data much larger.
- **Ownership is object identity.** A layer belongs to a load because its data
  is that array, so a copy, a rename, a reorder or a duplicate never confuses
  one group for another, and the plugin never modifies a layer it did not load.
- **A file that changes underneath is refused rather than half-read**, and a
  layer whose dimensionality no longer matches what it claims is left alone.
- Multiple files at once, each with its own row, its own selection and its own
  units.

Requires Python 3.11+, napari 0.7+ and either Qt binding.

[Unreleased]: https://github.com/N-Friederich/napari-nd2/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/N-Friederich/napari-nd2/releases/tag/v0.1.0
