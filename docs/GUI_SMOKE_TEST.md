# GUI smoke test

Everything below needs a real napari window. The automated suite drives a
`ViewerModel` offscreen and stands in for the window, because a real
`napari.Viewer` segfaults under `QT_QPA_PLATFORM=offscreen` on the development
machine. A real window does work there against the Mac's own window
server, with that variable unset, and `docs/make_demo.py` records the README
media that way. What the suite covers is the reader, the insertion, the ticket,
ownership, the prefill and the two-file case on real data. It does not cover
dock creation, `show()`, `raise_()`, focus, a real drag-and-drop, or which viewer
a drop is assigned to when two windows are open. Those are marked
CONFIGURED_NOT_OBSERVED in the ledger and this is how they get observed.

Run it by hand before a release, and after any change to `_bridge.py`,
`_reader.py::get_reader` or the widget's `prefill`.

## Before you start

    /opt/homebrew/anaconda3/envs/napari/bin/python -c "import napari_nd2; print(napari_nd2.__file__)"

Confirm the path is the copy you mean to test. A non-editable install in
site-packages shadows a checkout silently, which has cost this project a session
before. Then launch napari with no plugin preloaded:

    /opt/homebrew/anaconda3/envs/napari/bin/napari

You need at least one ND2. `python scripts/download_samples.py` fetches one.

Record the napari version, the plugin version and the operating system with your
results. An answer without them is not an observation.

---

## 1. One file, dropped

**Do:** drag a single `.nd2` from a file manager onto the canvas.

**Look for:**

1. The image appears, one layer per channel of the first position, named
   `<file>_<channel>`.
2. The **ND2 Loader** dock appears **once**, on the right.
3. It is filled in: the path field shows the file, Axes and Voxel size describe
   it, the position list has the first position ticked and no other, and every
   channel is ticked except any whose name reads blank.
4. The memory and summary lines quote figures for that file, not dashes.

**Failure:** no dock. Two docks. A dock that is empty or still describes another
file. The wrong position ticked, or layers from a position other than the first.
Any traceback in the console, or a notification you did not expect, is a failure
even if the pixels look right.

---

## 2. Close the dock, drop again

**Do:** close the ND2 Loader dock with its x. Drag the same file in again.

**Look for:** the dock comes back, filled in for the new drop, and there is still
exactly one of it.

**Failure:** two docks side by side, or a second tab of the same widget. napari
returns an already-registered dock rather than building another, and the plugin
calls `show()` and `raise_()` on what it gets back. Duplication would mean that is
not happening.

**Also try:** collapse the dock to a tab behind another plugin's panel, then drop
again. It should come to the front. If it stays behind, `raise_()` is not
reaching it.

---

## 3. Two files, one after another

**Do:** drop file A. Wait for it to finish. Drop file B.

**Look for:**

1. Both files' layers are in the viewer. Nothing from A was removed.
2. The dock is filled in from **B**, the one that finished last.
3. Select a layer from A and read the line under **Already-loaded layers**: it
   names A's file and counts A's layers. Select one of B's: it names B.

**Failure:** A's layers gone or replaced. The panel describing A after B landed.
The units line counting layers from both files as one group.

**Then try:** drop A and B together in one drag, without Shift. Both should load
as two separate groups and the dock should appear once, not twice.

**And:** drop A and B together **with Shift held**. That is a stacking request and
is refused, with a message naming the files and saying to open them separately.
No layers should appear. A partial load here is a failure.

---

## 4. From napari's own console

**Do:** open the IPython console in napari (the `>_` button) and run

    viewer.open("/full/path/to/file.nd2", plugin=None)

**Look for:** the layers arrive AND the dock opens prefilled, exactly as for a
drop.

This is deliberate and is worth confirming rather than assuming. A programmatic
open on the GUI thread is indistinguishable from a drop at the reader boundary,
so the plugin does not try to tell them apart. If you would rather it stayed
quiet here, that is a design change, not a bug report.

**Then:**

    viewer.open("/full/path/to/file.nd2")

**Look for:** a `ValueError` from napari before any plugin runs. That is upstream:
`ViewerModel.open` defaults to `plugin='napari'`. It is not this plugin failing.

---

## 5. Two viewers, the documented limit

**Do:** from the console, run

    import napari
    second = napari.Viewer()

Arrange both windows so you can see them. Click the **first** viewer to focus it,
then drag a file onto the **second**.

**Look for:** which viewer gets the layers, and which one gets the dock.

**What is known:** the plugin captures the viewer from `napari.current_viewer()`
at the moment npe2 probes the file, and `current_viewer()` follows the most
recently active main window. Ownership, the prefill and the warning lines are all
per viewer and are correct for whichever viewer is captured. What is NOT
established is whether napari's drop handling makes the target window current
before the probe runs. If it does not, a drop onto an unfocused second viewer
puts its layers in one window and its dock in the other.

**Record whichever happens.** If they diverge, that is the two-viewer limit and it
belongs in the README as a stated limitation, because there is no reliable way
for a reader to learn which window asked. If they agree, say so and the row can
be closed.

---

## 6. The two warning lines

**Do:** with an ND2 loaded, add an annotation layer of any kind from napari's own
buttons (Points is quickest). Then delete it again.

**Look for:** a line above the **px | µm** control appears, in amber with a
warning icon, saying how many annotation layers there are and that they are not
transformed with ND2 images. It goes when the layer does.

**Failure:** the line does not appear. It appears but stays after the layer is
deleted. It claims the annotations belong to the image.

**Do:** load a large file lazily, one where the summary line says a 3D switch
would pull a large fraction of free memory.

**Look for:** a second amber line under the summary saying what a switch to 3D
would read and what share of free memory that is.

**Failure:** the line appears for a small file, or is absent for one that would
read most of the machine's memory.

---

## Reporting

For each numbered section: PASS, FAIL, or NOT RUN, with the napari version, the
plugin version, the OS, and what you actually saw. A section you did not run is
NOT RUN, not PASS. That distinction is the whole point of this file.
