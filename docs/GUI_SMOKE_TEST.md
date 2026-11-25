# GUI smoke test

Everything below needs a real napari window. The automated unit suite drives a
`ViewerModel` offscreen, while `tests/test_real_drop_gui.py` runs an automated
synthetic `QDropEvent` drop in a real window (and under Xvfb on Linux CI). What
cannot be simulated synthetically is an OS Finder/Explorer drag-and-drop, focus
behaviour across two real windows, and visual inspection of dock appearance.

Run this checklist by hand before a release, and after any change to
`_bridge.py`, `_reader.py::get_reader`, `_display.py`, or `_widget.py::prefill`.

## Before you start

```bash
python -c "import napari_nd2_loader; print(napari_nd2_loader.__file__)"
```

Confirm the path is the copy you mean to test. A non-editable install in
site-packages shadows a checkout silently. Then launch napari with no plugin
preloaded:

```bash
napari
```

You need at least one multi-position ND2 file. `python scripts/download_samples.py`
fetches `header_test1.nd2`, and `python docs/make_demo.py` caches the Zenodo
multi-position stack `StainingA_SphereCtrl_006.nd2` under `.data/napari-nd2-loader/`.

If a real Finder drag ever stalls or freezes on macOS, capture a main-thread
stack trace while stalled (for example with `py-spy dump --pid <pid>` or Python's
`faulthandler`) and attach it to a bug report.

Record the napari version, the plugin version, and the operating system with
your results.

---

## 1. Real Finder/Explorer drag of one multi-position file

**Do:** drag a multi-position `.nd2` (such as `StainingA_SphereCtrl_006.nd2` or
your own multi-position stack) from Finder or File Explorer onto the napari
canvas.

**Look for:**

1. The drop completes promptly without stalling the event loop.
2. The first position loads, one layer per kept channel, named
   `<file>_<channel>` when position 0 is unnamed (or `<file>_pos0 · <name>_<channel>`
   when the file names positions in its XY-position loop), shown as an additive
   composite over an opaque base in wavelength colours with sampled initial
   contrast limits and full dtype slider range (0 to 65535 on 16-bit stacks) on
   scalar channels (for `StainingA`, `mCherry` magenta over `Cy5` cyan, with
   `Black [C0]` and `Black [C2]` left unticked).
3. The **ND2 Loader** dock appears **once** on the right, filled in for that
   file: the file list shows the file, the **What is in it** section shows size,
   bit depth, pixel/Z spacing, and objective and acquisition date when recorded,
   `pos0` (or `pos0 · <name>`) is ticked, **Units** is set to **Pixels**,
   **Advanced: resize the image** is collapsed, and the main button reads
   **Update**.
4. The memory and summary lines quote figures in MB or GB, not dashes.

**Failure:** window hang or multi-second freeze, no dock, two docks, an empty
dock, positions beyond `pos0` loaded, blank channels loaded on top, or any
unexpected traceback or notification.

---

## 2. Gallery and per-file Units through Update

**Do:** tick a second position (`pos1`) and click **Update**. Then select
**Calibrated (µm)** under **Units** and click **Update** again. Switch napari to
3D and tilt the stack.

**Look for:**

1. Clicking **Update** after ticking `pos1` adds the second position without
   rebuilding `pos0`, copies each channel's current contrast limits onto `pos1`
   so both tiles match by eye, turns napari's grid **gallery on automatically**
   (`pos0` and `pos1` side by side), and refits the camera so both tiles are
   fully visible.
2. Clicking **Update** after selecting **Calibrated (µm)** rescales the layers
   in place without rebuilding them, refits the camera, and switches the scale
   bar to `µm` (no spurious "Inconsistent units" toast).
3. Switching to 3D shows true physical Z proportions.
4. Unticking `pos1` and pressing **Update** turns the gallery off, refits the
   camera, and restores napari's normal grid stride (clicking napari's grid
   button shows channels in separate tiles with no "stride too large" warning).

**Failure:** gallery does not turn on, tiles are cropped after Update, layers
flicker/rebuild on unit switch, scale bar does not update, or stale stride
warning appears after leaving gallery mode.

---

## 3. Close the dock, drop again

**Do:** close the **ND2 Loader** dock with its close button. Drag the same file
in again.

**Look for:** the dock comes back filled in for the new drop, and there is still
exactly one dock.

**Also try:** collapse the dock behind another tab, then drop again. It should
come to the front via `raise_()`.

---

## 4. Two files, one after another

**Do:** drop file A, wait for it to finish, then drop file B.

**Look for:**

1. Both files' layers are in the viewer. Nothing from A is removed.
2. The dock switches to **B**, the one that finished last, with **Units** set to
   **Pixels** for B even if A was switched to **Calibrated (µm)**.
3. Clicking file A's row in the file list restores A's selection and **Units**
   radio. If A is in micrometres and B is in pixels, the state line notes the
   mixed units.
4. Drop A and B together without Shift: both load as separate rows/groups and
   the dock opens once.
5. Drop A and B together **with Shift held**: refused with a clear message
   naming the files, and no partial layers appear.

---

## 5. From napari's IPython console

**Do:** open napari's console (`>_`) and run:

```python
viewer.open("/full/path/to/file.nd2", plugin="napari-nd2-loader")
```

**Look for:** the layers arrive and the dock opens prefilled, matching a drop.

On napari 0.7, also confirm that bare `viewer.open("/full/path/to/file.nd2")`
raises `ValueError` from napari before any plugin runs (upstream default
`plugin="napari"`).

---

## 6. Two viewers (documented behaviour)

**Do:** from the console, run `import napari; second = napari.Viewer()`. Arrange
both windows side by side, click the **first** viewer to focus it, then drag a
file onto the **second** viewer.

**Look for:** record which viewer receives the layers and which receives the
dock. Because `get_reader` captures `napari.current_viewer()` at probe time, if
the OS/napari does not activate the drop-target window before probing, layers
and dock can split across windows. Record what your platform does.

---

## 7. Warning lines (drawn layers and 3D virtual stack)

**Do:** with an ND2 loaded, add a Points or Labels layer from napari's layer
buttons, then delete it.

**Look for:** an amber warning line appears under **How to load** naming the
count of drawn layers and stating that they do not follow ND2 images when units
change. It disappears when the drawn layer is removed.

**Do:** select **Use virtual stack** on a large 3D file (or a file whose 3D
volume is a large fraction of free RAM).

**Look for:** the summary line quotes the 3D volume size, and an amber warning
line appears when switching to 3D would consume a large share of free memory.

---

## Reporting

For each numbered section record: **PASS**, **FAIL**, or **NOT RUN**, with the
napari version, plugin version, OS, and what you observed.
