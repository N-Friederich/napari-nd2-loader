# Technical details and internals

This document holds the reference details that a first-time user does not need
in the main [README](../README.md): coordinate metadata, change detection,
memory estimation, Update ownership rules, and programmatic entry points.

## Coordinate metadata (`physical_scale`)

Every image layer created by napari-nd2-loader stores the file's physical voxel size in
`layer.metadata["physical_scale"]`, regardless of whether the layer is currently
shown in **Pixels** or **Calibrated (µm)**.

- The value is a tuple with one entry per layer axis, for example `(Z, Y, X)` or
  `(T, Z, Y, X)`.
- Spatial axes (`Z`, `Y`, `X`) carry the calibrated spacing in micrometres as a
  positive `float`, or `None` when the file has no calibration for that axis.
- Non-spatial axes (`T`, or an unsplit channel axis) always carry `None`.
- Calibration is read from the file's own `axesCalibrated` flag rather than
  guessing from `voxel_size()`, because `nd2` returns `1.0` for uncalibrated
  axes and `1.0 µm` is also a real step size. Code reading `physical_scale` must
  handle `None`.

### Per-file unit switching rules

- Each file row in the **ND2 Loader** panel owns its own group of layers across
  all of its **Load** and **Update** presses. Opening or dropping the same path
  a second time creates a second independent row and group.
- Before switching a file's layers between **Pixels** and **Calibrated (µm)**,
  **Update** checks every layer in the group. If any layer is missing a
  calibrated voxel size on a spatial axis (for example a Z-stack with no Z step)
  or no longer matches its recorded dimensionality, the whole group stays put,
  the panel names the reason, and the **Units** radio snaps back.
- The active unit mode is read from the plugin's own layer metadata record, not
  inferred from `layer.scale` (a file with a real `1.0 µm` voxel size has the
  same numeric scale in both modes).
- If you edit `layer.scale` yourself, the panel reports that layer as changed by
  hand and leaves it out of unit labelling.
- Switching updates `layer.scale` and `layer.units`, preserves the displayed
  plane index (which napari would otherwise shift while holding world
  coordinates fixed), triggers a re-slice, and refits the camera while keeping
  3D view angles intact.
- On napari 0.7, napari's scale bar uses a single viewer-level unit string. The
  plugin sets it to `"um"` only when every loaded plugin layer agrees on
  micrometres and leading axis type. Mixing pixels with micrometres, or a
  `(T, Y, X)` timelapse with a `(Z, Y, X)` stack in micrometres, clears napari
  0.7's scale-bar unit and notes the mismatch in the state line. On napari 0.8+,
  napari resolves the scale-bar unit from per-layer `layer.units`.

### Session default API (internal helper)

The panel's **Units** radio defaults to **Pixels** when a viewer opens. Scripts
that want to pre-configure the session default for newly opened panels and
newly browsed rows can use the internal `_settings` helper:

```python
from napari_nd2_loader._settings import set_use_physical_scale, use_physical_scale

set_use_physical_scale(True, viewer)
assert use_physical_scale(viewer) is True
```

Settings are stored weakly per viewer in memory and never written to disk.
Changing this default does not overwrite existing file rows, already-loaded
layers, or drag-and-drop loads (drops always load in pixels). Memory and Resize
are likewise per-file choices that reset to defaults when opening another file;
pressing **Open** on an empty panel preserves radios ticked beforehand.

## Update, ownership, and layer identity

- **Ownership is object identity.** Each loaded layer is tracked by its array
  object (`layer.data`) and layer identity inside a per-viewer registry.
  Renaming, reordering, or duplicating a layer never confuses one group with
  another.
- **Assign a new array, do not mutate in place.** If a script replaces
  `layer.data = processed`, the object identity changes and **Update** refuses
  to overwrite or delete that layer. Writing in place with
  `layer.data[...] = processed` keeps the same object identity, so unticking
  that channel or changing memory mode will treat it as unmodified plugin data.
  Similarly, `layer.data.resize(..., refcheck=False)` keeps identity while
  changing dimensionality. **Update** checks dimensionality before rescaling and
  refuses the group by name if any layer's `ndim` changed.
- **Deleting a layer in napari's layer list does not untick its channel.** A
  tick means "I want this channel loaded", not "it is currently on screen". The
  next **Update** reloads the missing channel and reports how many added layers
  had been removed outside the panel. To remove a channel permanently, untick it
  and press **Update**.
- **Duplicate opens vs Browse.** Dropping a file again or typing its path and
  pressing **Open** creates a second row and second group of layers. Clicking
  **Browse...** on a path that is already open switches back to that existing
  row if the file on disk has not changed.
- **Two dock keys in napari.** A panel opened automatically by a drag-and-drop
  and one opened manually from **Plugins -> ND2 Loader** can be
  keyed differently by napari depending on how it was opened. Use one dock
  rather than keeping two open side by side.

## Display rules: composites, colours, and gallery

- **Composites.** Within each position, every channel layer is set to `additive`
  blending except the bottom-most visible layer, which is set to
  `translucent_no_depth` so it occludes positions and files beneath it. Hiding
  the bottom layer promotes the next visible channel in that position. If you
  change a layer's blending yourself, the plugin stops managing that layer's
  blending. When a composite's bottom-most visible layer is `additive` and
  another visible layer lies beneath that composite in the same tile (or stacked
  at the same origin when the grid is off), the state line notes that it adds
  onto the layers below.
- **Wavelength colours.** Colours come exclusively from each channel's emission
  wavelength metadata:
  - `<= 470 nm`: blue (DAPI, Hoechst, BFP)
  - `471-500 nm`: cyan (CFP, mTurquoise)
  - `501-545 nm`: green (GFP, FITC, YFP)
  - `546-640 nm`: magenta (red/orange probes)
  - `> 640 nm`: magenta, or cyan if magenta is taken, or yellow beside blue
  - No usable wavelength (DIC, brightfield, phase, white microscope display),
    blank channels, or single-channel files: gray. RGB files keep their own
    colours.
  - On collisions inside `546-640 nm`, probes are placed in descending
    wavelength order so the longer-wavelength red probe keeps magenta and the
    shorter orange probe shifts to yellow, then cyan, then gray (for example,
    Cy3 + mCherry becomes yellow + magenta, and Cy3 + mCherry + Cy5 becomes
    yellow + magenta + cyan). In shorter bins, the shorter wavelength keeps its
    bin colour.
- **Gallery grid.** When more than one position is loaded and the layer list
  consists solely of contiguous composites with equal channel counts, the plugin
  enables napari's grid with `stride = -n_channels` (so position 0 sits in the
  top-left tile) and refits the camera on **Load** / **Update** (never when you
  click napari's grid button). Layer transforms are never altered. When a
  gallery is no longer possible (foreign layer added, composite split,
  mismatched channel counts, or reduced to one position), the plugin turns off
  only a grid it enabled and restores the stride and shape it found beforehand
  (if you did not change them). When a gallery becomes possible again, it
  re-applies its stride only if the grid is off or still holds the values the
  plugin wrote, never over a grid you configured by hand. Editing
  `viewer.grid.stride` or `viewer.grid.shape` by hand transfers grid ownership
  to you and shows a one-time notice in the state line; turning napari's grid
  off clears that manual lock so the next **Load** or **Update** can re-apply
  the gallery and restore automatic grid shape.
- **Loop guard.** The display module enforces a re-entrancy depth cap and a
  deferred grid-echo mismatch cap. If an unexpected event loop ever trips the
  guard, display automation switches off cleanly for that viewer with one
  warning log line while leaving the viewer usable.
- **Sliders on load.** After **Load**, **Update**, or a drop, if any
  non-displayed axis slider lies outside the new layers' world extent, the
  plugin moves that axis to the middle of the new layers' extent and reports the
  move in the state line.
- **Position names.** Position names are read from `ND2File.experiment`'s
  `XYPosLoop` points (with fallback to `metadata.fields_of_view` /
  `metadata.positions`). Labels always keep the 0-based index first:
  `pos0 · A1` when the acquisition named the position, or `pos0` alone when
  unnamed. Long position names elide only the name after `pos{i} · ` inside the
  panel's width budget so the index stays readable while keeping the full label
  in the tooltip. When named (and not literally equal to `pos{i}`), the
  whitespace-normalised acquisition name is stored on
  `layer.metadata["napari_nd2_loader"]["position_name"]` (omitted when unnamed)
  and shown in the panel, layer names, and state line.
- **Sampled contrast limits and slider range.** Every newly added scalar image
  layer receives initial `contrast_limits` computed as the 1st and 99.5th
  percentiles over the first, middle, and last timepoints (`T`), middle `Z` (and
  middle of any other non-spatial axis), subsampled every 4th row and column
  (`::4, ::4`), while `layer.contrast_limits_range` is widened to the full dtype
  range (exact `(min, max)` for integer and boolean dtypes; a finite widened
  range covering `[0, 1]` and the initial limits for floating-point dtypes) so
  napari's contrast slider is never trapped inside the initial percentile
  window. When multiple positions are loaded together, sampled planes are pooled
  across all loaded positions per channel so every position of a channel starts
  with identical contrast limits; when **Update** adds a later position to a
  file whose channel is already in the viewer, the new position copies that
  channel's current viewer contrast limits with zero extra sampling reads. RGB
  layers receive no stretch and keep their true colours. In-memory layers sample
  directly from the NumPy array in RAM (zero extra disk reads); virtual stacks
  sample each `(T, mid Z)` frame once across all wanted channels of a position
  before per-channel splitting, so the read overhead is at most the sampled
  frames (1 per position for static stacks, up to 3 per position for
  timelapses). Sparse non-constant samples where the 1st and 99.5th percentiles
  coincide fall back to their finite `(min, max)`, and degenerate constant
  samples omit `contrast_limits` so napari applies its standard fallback.
  Existing layers keep their contrast limits across **Update** keep, rescale,
  and in-place reload operations.

## Acquisition metadata (`layer.metadata["napari_nd2_loader"]["acquisition"]`)

Every layer created by either the drag-and-drop reader or the **ND2 Loader**
panel stores the file's acquisition metadata under
`layer.metadata["napari_nd2_loader"]["acquisition"]`:

- Per channel (from `ND2File.metadata.channels[c]`): `excitation_wavelength_nm`,
  `emission_wavelength_nm`, `objective_name`, `objective_magnification`,
  `magnification_source`, `numerical_aperture`, `immersion_refractive_index`,
  `zoom_magnification` (`None` when not recorded), and `modality` (list of
  recorded modality strings).
- `magnification_source` records where `objective_magnification` came from:
  `"file"` when read from the file's numeric `dObjectiveMag` field (or legacy
  ND2 header), `"objective name"` when the file's numeric field was absent or
  `<= 0` and `nd2` parsed the magnification from the objective label string, or
  `None` when no magnification or provenance is available.
- Per file (from `ND2File.text_info`): `text_info` dict containing verbatim
  `description`, `date`, and `capturing` strings whenever present in the file.

When recorded, the objective name and acquisition date also appear in the
panel's **What is in it** box (eliding long objective labels cleanly inside the
panel's minimum width with the full text in the tooltip).

## Memory strategy and estimation

- **Automatic** chooses **Use virtual stack** (Dask) whenever the file has a
  time (`T`) axis or the estimated in-memory size of the selection exceeds half
  of currently available RAM.
- Two exceptions: requesting a resize (**Isotropic** or **Custom size**) forces
  **Automatic** into memory because only in-memory arrays are resampled, and
  while layers from a file are already in the viewer, **Automatic** repeats its
  existing choice instead of bouncing between virtual stack and memory on every
  **Update**.
- **Estimates are approximate.** Figures shown in MB or GB are calculated from
  array shapes, bit depth, and ND2 chunk layout rather than measured. Peak RAM
  during an in-memory load can briefly exceed the final array size, and a
  virtual stack still decodes and caches displayed planes inside napari.
- **Drop reads only the first position.** Both the virtual-stack and in-memory
  drop paths open via `to_dask(wrapper=False, copy=True)` and read only position
  0 from disk (channels within an interleaved frame are decoded together and
  only the wanted channels are kept in memory). If `to_dask` cannot open a file,
  the drop reader raises `LazyUnavailableError` instead of silently reading the
  entire file into memory, pointing you to the panel where you can confirm
  explicitly.
- **3D virtual stack warning.** Switching a virtual stack to 3D forces napari to
  read the entire Z volume immediately. The panel estimates that 3D volume size
  beforehand and displays a warning line when it is large relative to free RAM.
  There is deliberately no confirmation dialog on the 2D/3D click because napari
  begins reading before a plugin could interrupt it.

## Change detection on disk

Because metadata and pixels are read separately and virtual stacks reopen the
file for each newly requested slice, napari-nd2-loader stamps each file by device,
inode, byte length, and modification time when first inspected. That stamp is
re-checked before every read and on every Dask block before returning pixels to
napari. If a file is truncated, replaced, or overwritten while open, the read is
refused with `SourceChangedError` naming the file instead of returning silent
zero-filled frames.

This is practical change detection rather than cryptographic hashing: restoring
a file's original byte length and modification timestamp after editing will
bypass it.

## Opening files from Python

napari's `viewer.open(path)` defaults to `plugin="napari"` across napari 0.7 to
0.10, which does not handle `.nd2` files and raises `ValueError` before
consulting plugins. Name this plugin explicitly:

```python
layers = viewer.open("stack.nd2", plugin="napari-nd2-loader")
```

Passing `plugin=None` lets napari choose based on installed readers and user
preferences.

For headless scripts with no viewer and no Qt dependency:

```python
import npe2

npe2.PluginManager.instance().discover()
layers = npe2.read(["stack.nd2"], plugin_name="napari-nd2-loader", stack=False)
```

This returns `(data, metadata, "image")` tuples using the fixed drop defaults
(first position, non-blank channels, full T/Z, pixel coordinates, Automatic
memory strategy). It offers none of the panel's interactive choices.

## Testing against real files

The unit test suite runs offscreen against synthetic stand-ins and the public
sample `header_test1.nd2` fetched by `scripts/download_samples.py`. See
[CONTRIBUTING.md](../CONTRIBUTING.md) for `ND2_TEST_FILES` and
`ND2_MAX_LOAD_GIB`, [docs/SAMPLE_DATA.md](SAMPLE_DATA.md) for sample
provenance, and [docs/GUI_SMOKE_TEST.md](GUI_SMOKE_TEST.md) for the manual
real-window checklist.
