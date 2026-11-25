# Sample data

The opt-in real-file tests need a real ND2. None is committed: they are other
people's data, they are large, and this repository has no licence to
redistribute them. `scripts/download_samples.py` fetches them on request and on
request only.

```
python scripts/download_samples.py
ND2_TEST_FILES=.data/napari-nd2-loader pytest tests/test_real_files.py
```

Nothing imports that script. It sits in `scripts/`, which is not part of the
installed package, so there is no path from installing the plugin, from napari
discovering it, or from opening a file to any network access. Files land in
`.data/napari-nd2-loader/`, which is gitignored and pruned from both the wheel and the
sdist. Nothing searches your home directory or your working directory.

`docs/make_demo.py`, which records the README media, takes the same care and is
under the same rule. Run with no arguments it fetches exactly one file, the
Zenodo member recorded below, only when it is not already present, verifying
its CRC-32 on inflation and its size and SHA-256 before every use. A cached file that does not match
is refused and never opened. `--input PATH` records a file of your own instead,
and nothing else is ever searched for: no environment variable, no
home-directory glob, no working-directory search.

Each download goes to a temporary file in the same directory, is checked against
the recorded byte count and SHA-256, and is renamed into place only once both
match. An interrupted fetch leaves nothing a later run could mistake for a good
file.

## header_test1.nd2

| | |
| --- | --- |
| creator | Jonas Dorn |
| source page | <https://downloads.openmicroscopy.org/images/ND2/jonas/> |
| direct download | <https://downloads.openmicroscopy.org/images/ND2/jonas/header_test1.nd2> |
| licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| licence record | `readme.txt` and `COPYING`, in the same directory as the file |
| filename | `header_test1.nd2` |
| size | 30,666,752 bytes |
| sha256 | `ab054970ac2872e2616f6cde753512e66fa7057501eb881405ec5727c44a7f31` |
| first retrieved | 2026-08-19 |
| re-verified | 2026-08-28 |

### The licence, checked at the source rather than carried forward

Re-verified on 2026-08-28 before the README media were recorded from this file,
because a licence taken on trust is not a licence. The directory that serves the
file also serves the terms:

* `readme.txt` says, in full: "Sample Nikon ND2 files (c) by Jonas Dorn. These
  files are licensed under a Creative Commons Attribution 4.0 International
  License."
* `COPYING` holds the full CC BY 4.0 legal text, beginning "Attribution 4.0
  International".

The direct URL was re-checked the same day and answers `200` with
`Content-Length: 30666752`, matching the recorded byte count exactly, and the
local copy still hashes to the recorded SHA-256.

CC BY 4.0 permits redistribution and **adaptation**, including commercially,
provided the creator is credited. That is what makes the README media possible.

### What it is used for

The opt-in real-file tests, and only those. It is the only file in the
maintainer's reach with a real time axis, which is why it is here: everything
about T was previously tested against stand-ins alone, and that is the pattern
that let three defects through. It is also anisotropic by a factor of
0.5 / 0.12863494437945 = 3.887, so it exercises the isotropic resample on real
numbers rather than on chosen ones. The README media were recorded from it until
2026-09-04; they now come from the file below.

Measured with nd2 0.11.2 on the retrieved copy:

```
sizes : {'T': 7, 'Z': 3, 'C': 2, 'Y': 520, 'X': 696}
dtype : uint16    is_rgb: False    is_legacy: False
voxel : VoxelSize(x=0.12863494437945, y=0.12863494437945, z=0.5)
chunks: (1, 1, 2, 520, 696)
channels: ['PSM_GFP', 'Jonas_DIC']
```


## StainingA_SphereCtrl_006.nd2

One member of a Zenodo archive from Lennart Hilbert's lab. The archive is
23.5 GB and is never downloaded: `docs/make_demo.py` fetches the member's
compressed bytes by HTTP Range request from a pinned offset and inflates them
locally, which is about 510 MB over the network for a 1.28 GB file. Zenodo
files are immutable per record version, which is what makes a pinned offset
safe; the entry's name is still checked before a byte of image data is read.

| | |
| --- | --- |
| creator | Lennart Hilbert, Karlsruhe Institute of Technology |
| record | Analysis of antibody signal loss for elongating RNA polymerase II upon transcription inhibition |
| record page | <https://zenodo.org/records/5229988> |
| DOI | [10.5281/zenodo.5229988](https://doi.org/10.5281/zenodo.5229988) |
| archive | `Antibodies_FPTest.zip`, 23,531,599,824 bytes |
| member | `S2P_S5P_Controls_9Aug2021/ABComboA_Ctrl/StainingA_SphereCtrl_006.nd2` |
| licence | Creative Commons Attribution 4.0 International (CC BY 4.0), stated on the record |
| size | 1,281,073,152 bytes (509,503,721 compressed) |
| crc32 | 957027151 |
| sha256 | `280d4e49dfda95266921f773b968d2301d37286cfa241599f37e414afddf9f1d` |
| first retrieved | 2026-09-04 |

Measured with nd2 0.11.2 on the retrieved copy:

```
sizes : {'P': 4, 'Z': 27, 'C': 4, 'Y': 1036, 'X': 1430}
dtype : uint16    is_rgb: False    is_legacy: False
voxel : VoxelSize(x=0.065074530768122, y=0.065074530768122, z=0.2)
chunks: (1, 1, 4, 1036, 1430)
channels: ['Black', 'mCherry', 'Black', 'Cy5']
```

Chosen for the recording because it has several positions, several channels,
and a Z step three times the pixel size, so a switch to microns visibly
stretches the stack, and because it is the smallest such file in the record.
The two channels called `Black` are what NIS-Elements recorded for planes taken
with no probe. They hold real pixels, sensor noise between 30 and 199 where
mCherry and Cy5 reach 396 and 2823, which napari's auto-contrast stretches to a
flat grey. One of them is the file's first channel, and the plugin turns each
group the right way up after a load so the layer list reads C0 first, which
puts C0 at the top of the render stack, so a drop of this file used to open on
that grey. This file is why `black` is in the blank-channel rule: the drop
leaves both out, and the recording shows what the default does rather than
working around it. Every member of this record and of record 4972012 was inventoried
from its header before this one was chosen; the inventory is in the
maintainer's notes.

### The media derived from it, and how they were altered

`docs/demo.gif`, `docs/screenshot-panel.png` and `docs/screenshot-loaded.png` are
derivative works of this file and are covered by the same attribution
requirement. What was done to the pixels, so the derivation is on the record:

* **a subset**: two of four positions and two of four channels are shown;
* **cropped** to what a napari canvas shows at the recorded window size;
* **scaled**, the GIF from a 1360 x 860 window down to 880 x 556;
* **animated**: the GIF is 304 frames at 10 fps (30.4 s) of one continuous
  session;
* **quantised**: the GIF is reduced to a 256-colour palette by ffmpeg
  (`palettegen` then `paletteuse`), so its colours are not the source's;
* **displayed with plugin default contrast**: each scalar channel uses the
  plugin's own sampled contrast limits (1st and 99.5th percentiles over the
  middle Z slice, every 4th row and column, shared across positions of the same
  channel, with full dtype slider range and no script-side contrast adjustment),
  so displayed intensities are mapped to screen rather than raw counts;
* **rendered in 3D** by napari's maximum-intensity projection for the final
  beats, zoomed out via visible mouse-wheel scroll events and tiled
  automatically by the plugin's multi-position gallery;
* **overlaid with a drawn cursor**: the GIF has an arrow pointer and a click ring
  painted into each frame by the recorder, scaled to the window's pixel ratio.
  It is not a screen-captured pointer, and every click, scroll, and drag it
  depicts corresponds to a real Qt event sent to that widget. The two PNGs carry
  no cursor overlay.

Attribution for those three files is "Lennart Hilbert, CC BY 4.0,
doi:10.5281/zenodo.5229988", and this section is where it lives. To cite the
data itself:

> Hilbert, L. (2021). Analysis of antibody signal loss for elongating RNA
> polymerase II upon transcription inhibition [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.5229988
