"""Record the README demo GIF and screenshots from a real napari session.

Run it, get the same recording. That is the design constraint, because the
panel keeps changing and the recording has to be regenerated rather than
redone by hand:

    python docs/make_demo.py

That is the whole command. It fetches one public ND2 from Zenodo the first
time (about 510 MB compressed, cached under .data/), verifies it, and records
docs/demo.gif, docs/screenshot-panel.png and docs/screenshot-loaded.png from
one continuous session. ``--input PATH`` records your own file instead, and the
path then appears in the panel's file field, so use the default for anything
published.

Two consequences of "the same recording". The cursor is drawn into each frame
rather than moved through the OS, because a real pointer depends on where the
window landed and how fast the machine is. And every waypoint is resolved from
the live Qt widgets at record time, so the cursor follows the layout instead of
the layout having to match hardcoded pixels. Every click is a real Qt event
sent to the widget it is drawn over, and nothing calls the loader's internals.

The recording opens with the file dragged onto the canvas. There is no OS
pointer and no OS drag: the events a real drop delivers, a drag enter, drag
moves and the drop itself with the file's URL as mime data, are posted to the
widget a real drop would reach, found the way Qt finds it, so napari's own drop
handler runs and the reader and the dock open exactly as they do for a user.
The run records the call stacks that reached the reader and the dock and
refuses to go on unless the reader was called from that handler.

Needs ffmpeg on PATH and a display. Not part of the test suite and not imported
by the plugin: it drives a real viewer with a real GL canvas.
"""

from __future__ import annotations

import os
import sys
import json
import time
import zlib
import shutil
import struct
import hashlib
import argparse
import tempfile
import contextlib
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

# Recording geometry. The window is WINDOW_W x WINDOW_H and the GIF is scaled
# to WIDTH keeping the aspect. Taller than a laptop screen on purpose: the
# panel is about 1450 px of content and the recording scrolls it, and a 1000
# px viewport keeps a whole group box in view at every beat. Qt allows a
# window taller than the screen, and the screenshot is taken from the widget
# tree rather than from the screen, so nothing is lost off the bottom.
WINDOW_W, WINDOW_H = 1100, 1000
WIDTH = 900
FPS = 10

#: Dock width. Wide enough that no line in the panel wraps awkwardly and the
#: file field shows the file name.
DOCK_W = 360

CURSOR_RGB = (250, 250, 250)
CURSOR_EDGE = (20, 20, 20)
CLICK_RING_FRAMES = 3


def ease_in_out(t: float) -> float:
    """Smoothstep. Linear motion reads as mechanical. This reads as a hand."""
    return t * t * (3.0 - 2.0 * t)


def draw_cursor(frame: np.ndarray, x: int, y: int, *, ring: float = 0.0) -> None:
    """Draw an arrow pointer into ``frame`` at ``(x, y)``, in place.

    A click is a brief expanding ring rather than a colour change, because a
    colour change is easy to miss at 10 fps and a ring is not.
    """
    height, width = frame.shape[:2]

    if ring > 0.0:
        radius = int(6 + 14 * ring)
        alpha = 1.0 - ring
        yy, xx = np.ogrid[:height, :width]
        distance = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        band = np.abs(distance - radius) < 1.6
        frame[band] = (frame[band] * (1 - alpha) + np.array(CURSOR_RGB) * alpha).astype(frame.dtype)

    # A filled triangle, outlined so it stays visible on both light and dark.
    for row in range(18):
        yp = y + row
        if not (0 <= yp < height):
            continue
        span = max(1, int(row * 0.62))
        for col in range(span):
            xp = x + col
            if 0 <= xp < width:
                edge = col >= span - 2 or row >= 16
                frame[yp, xp] = CURSOR_EDGE if edge else CURSOR_RGB


def local_to_window(widget, point, window) -> tuple[int, int]:
    """A point in ``widget``'s own coordinates, in window coordinates.

    ``mapTo`` needs ``window`` to be an ancestor of ``widget``. A modal dialog is
    a top-level window of its own, so for those the point goes out to screen
    coordinates and back in.
    """
    if window.isAncestorOf(widget):
        mapped = widget.mapTo(window, point)
        return mapped.x(), mapped.y()
    mapped = window.mapFromGlobal(widget.mapToGlobal(point))
    return mapped.x(), mapped.y()


def _qimage_to_array(image) -> np.ndarray:
    """A QImage as an (h, w, 3) uint8 array, honouring the row stride."""
    from qtpy.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    bits = image.constBits()
    if hasattr(bits, "setsize"):
        bits.setsize(image.sizeInBytes())
    buffer = np.frombuffer(bits, dtype=np.uint8, count=height * stride)
    # Rows first, then the padding at the end of each row is dropped: a row
    # holds 3 * width bytes of pixels and then whatever brings it to a
    # multiple of four, which is not a whole pixel.
    return buffer.reshape(height, stride)[:, : 3 * width].reshape(height, width, 3).copy()


def _resize_nearest(patch: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = (np.arange(height) * (patch.shape[0] / height)).astype(int).clip(0, patch.shape[0] - 1)
    cols = (np.arange(width) * (patch.shape[1] / width)).astype(int).clip(0, patch.shape[1] - 1)
    return patch[rows][:, cols]


def _paste(frame: np.ndarray, patch: np.ndarray, top: int, left: int) -> None:
    fh, fw = frame.shape[:2]
    ph, pw = patch.shape[:2]
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(fh, top + ph), min(fw, left + pw)
    if y0 >= y1 or x0 >= x1:
        return
    frame[y0:y1, x0:x1] = patch[y0 - top : y1 - top, x0 - left : x1 - left]


def _write_png(frame: np.ndarray, path: Path) -> None:
    """Save an RGB array through Qt, so there is no extra image dependency."""
    from qtpy.QtGui import QImage

    height, width = frame.shape[:2]
    contiguous = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
    image = QImage(contiguous.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    image.copy().save(str(path))


#: The document icon the pointer carries during the drag, in pixels.
GLYPH_W, GLYPH_H = 30, 36


def _render_file_glyph() -> np.ndarray:
    """A small page with a folded corner reading "nd2", as an (h, w, 4) RGBA array.

    Drawn once through Qt so the recording needs no image library, and carried
    beside the pointer while the file is dragged, so a reader of the GIF sees a
    file arriving rather than a pointer wandering onto the canvas.
    """
    from qtpy.QtGui import QPen, QFont, QBrush, QColor, QImage, QPainter, QPolygon
    from qtpy.QtCore import Qt, QRect, QPoint

    image = QImage(GLYPH_W, GLYPH_H, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    fold = 8
    right, bottom = GLYPH_W - 2, GLYPH_H - 2
    page = QPolygon(
        [QPoint(1, 1), QPoint(right - fold, 1), QPoint(right, 1 + fold), QPoint(right, bottom), QPoint(1, bottom)]
    )
    painter.setPen(QPen(QColor(*CURSOR_EDGE), 2))
    painter.setBrush(QBrush(QColor(*CURSOR_RGB)))
    painter.drawPolygon(page)
    painter.drawLine(right - fold, 1, right - fold, 1 + fold)
    painter.drawLine(right - fold, 1 + fold, right, 1 + fold)
    font = QFont()
    font.setPixelSize(10)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(*CURSOR_EDGE))
    painter.drawText(QRect(1, 12, GLYPH_W - 2, GLYPH_H - 14), Qt.AlignmentFlag.AlignCenter, "nd2")
    painter.end()
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    bits = image.constBits()
    if hasattr(bits, "setsize"):
        bits.setsize(image.sizeInBytes())
    stride = image.bytesPerLine()
    buffer = np.frombuffer(bits, dtype=np.uint8, count=GLYPH_H * stride)
    return buffer.reshape(GLYPH_H, stride)[:, : 4 * GLYPH_W].reshape(GLYPH_H, GLYPH_W, 4).copy()


def _paste_alpha(frame: np.ndarray, patch: np.ndarray, top: int, left: int) -> None:
    """Composite an RGBA patch onto an RGB frame, in place, clipped to the frame."""
    fh, fw = frame.shape[:2]
    ph, pw = patch.shape[:2]
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(fh, top + ph), min(fw, left + pw)
    if y0 >= y1 or x0 >= x1:
        return
    part = patch[y0 - top : y1 - top, x0 - left : x1 - left]
    alpha = part[..., 3:4].astype(np.float32) / 255.0
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (region * (1 - alpha) + part[..., :3].astype(np.float32) * alpha).astype(frame.dtype)


def _drop_target(window, point):
    """The widget a drop at ``point``, in window coordinates, is delivered to.

    Qt gives a drop to the widget under the pointer or, when that one does not
    accept drops, to the nearest ancestor that does. Resolved the same way here
    rather than aimed at a widget by name, so the handler that runs is the one a
    real drop reaches. On napari 0.7 that is the viewer widget around the
    canvas. On 0.8 and 0.9 an empty viewer shows a welcome overlay widget over
    the canvas, which takes the drop and hands the event to that same viewer
    widget's handler. The run records which one it was and checks the handler
    rather than assuming it.
    """
    widget = window.childAt(point)
    while widget is not None and not widget.acceptDrops():
        widget = widget.parentWidget()
    if widget is None:
        raise LookupError("nothing under the pointer accepts drops -- is the canvas where it was?")
    return widget


@contextlib.contextmanager
def _route_probe():
    """Record who called the reader and who opened the dock, to prove the route.

    The claim the opening makes is that the file went in through napari's own
    drop handler and the dock opened the way it opens for a user. The two
    functions at the ends of that path are wrapped for the duration and note the
    call stack that reached them. ``produce`` refuses to go on unless the reader
    was called from ``QtViewer.dropEvent`` and the dock from the bridge's
    deferred open. What the two functions do is unchanged.
    """
    import traceback

    import napari_nd2._bridge as bridge
    import napari_nd2._reader as reader

    seen: dict[str, list] = {"reader": [], "dock": []}
    real_read, real_show = reader.reader_function, bridge.show_prefilled

    def stack() -> list[str]:
        return [f"{Path(frame.filename).name}:{frame.name}" for frame in traceback.extract_stack()[:-2]]

    def read(path):
        seen["reader"].append({"path": str(path), "stack": stack()})
        return real_read(path)

    def show(viewer, snapshot):
        seen["dock"].append({"stack": stack()})
        return real_show(viewer, snapshot)

    reader.reader_function, bridge.show_prefilled = read, show
    try:
        yield seen
    finally:
        reader.reader_function, bridge.show_prefilled = real_read, real_show


class Recorder:
    """Collects frames, moves a drawn cursor between waypoints, drives real controls."""

    def __init__(self, viewer) -> None:
        self.viewer = viewer
        self.window = viewer.window._qt_window
        self.frames: list[np.ndarray] = []
        self.cursor = (40, 40)
        #: Frame index at which each named beat became visible.
        self.beats: dict[str, int] = {}
        #: The file glyph drawn beside the pointer while a file is being dragged.
        self.carrying: np.ndarray | None = None
        self._glyph = _render_file_glyph()

    def mark(self, name: str) -> None:
        self.beats[name] = len(self.frames)

    def _grab(self, ring: float = 0.0) -> None:
        from qtpy.QtWidgets import QApplication

        QApplication.processEvents()
        frame = np.asarray(self.viewer.window.screenshot(canvas_only=False, flash=False))
        frame = frame[..., :3].copy()
        self._paste_modal_dialog(frame)
        draw_cursor(frame, self.cursor[0], self.cursor[1], ring=ring)
        if self.carrying is not None:
            _paste_alpha(frame, self.carrying, self.cursor[1] + 14, self.cursor[0] + 12)
        self.frames.append(frame)

    def _paste_modal_dialog(self, frame: np.ndarray) -> None:
        """Draw the active modal dialog into the frame, where it is on screen.

        ``window.screenshot`` grabs the main window and nothing else, so without
        this a confirmation the loader raises is absent from the recording while
        the cursor clicks something that is not there.
        """
        from qtpy.QtCore import QPoint
        from qtpy.QtWidgets import QApplication

        dialog = QApplication.activeModalWidget()
        if dialog is None or not dialog.isVisible():
            return
        pixmap = dialog.grab()
        patch = _qimage_to_array(pixmap.toImage())
        height, width = patch.shape[:2]
        shot_ratio = frame.shape[1] / max(1, self.window.width())
        scale = shot_ratio / (pixmap.devicePixelRatio() or 1.0)
        if abs(scale - 1.0) > 1e-3:
            patch = _resize_nearest(patch, max(1, round(height * scale)), max(1, round(width * scale)))
        origin = self.window.mapFromGlobal(dialog.mapToGlobal(QPoint(0, 0)))
        _paste(frame, patch, round(origin.y() * shot_ratio), round(origin.x() * shot_ratio))

    def hold(self, frames: int) -> None:
        """Stay still, so the viewer can be read."""
        for _ in range(frames):
            self._grab()

    def move_to(self, target: tuple[int, int], frames: int = 5) -> None:
        start = self.cursor
        for step in range(1, frames + 1):
            t = ease_in_out(step / frames)
            self.cursor = (
                round(start[0] + (target[0] - start[0]) * t),
                round(start[1] + (target[1] - start[1]) * t),
            )
            self._grab()

    def click(self) -> None:
        for step in range(CLICK_RING_FRAMES):
            self._grab(ring=(step + 1) / CLICK_RING_FRAMES)

    # ---- real interactions -------------------------------------------------

    def click_widget(self, widget, *, settle: int = 2, at_indicator: bool = False) -> None:
        """Move the pointer onto ``widget`` and click it for real.

        ``at_indicator`` aims at the left edge, which is where a checkbox's box
        is: the middle of a wide checkbox is its label and does nothing.
        """
        from qtpy.QtCore import Qt, QPoint
        from qtpy.QtTest import QTest

        where = QPoint(9, widget.height() // 2) if at_indicator else QPoint(widget.width() // 2, widget.height() // 2)
        self.move_to(local_to_window(widget, where, self.window))
        self.click()
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=where)
        self.hold(settle)

    def type_into(self, edit, text: str, *, per_frame: int = 4) -> None:
        """Type ``text`` into a line edit a few characters per frame, as real key events."""
        from qtpy.QtCore import QPoint
        from qtpy.QtTest import QTest

        self.move_to(local_to_window(edit, QPoint(edit.width() // 2, edit.height() // 2), self.window))
        self.click()
        edit.setFocus()
        for start in range(0, len(text), per_frame):
            QTest.keyClicks(edit, text[start : start + per_frame])
            self._grab()

    def drag_widget(self, widget, start_frac: float, end_frac: float, *, frames: int = 15) -> None:
        """Press on ``widget``, move across it, release, as a user drags a slider."""
        from qtpy.QtCore import Qt, QPoint
        from qtpy.QtTest import QTest

        span, fixed = widget.width(), widget.height() // 2

        def point(fraction: float) -> QPoint:
            return QPoint(max(1, min(span - 1, int(span * fraction))), fixed)

        first = point(start_frac)
        self.move_to(local_to_window(widget, first, self.window))
        QTest.mousePress(widget, Qt.MouseButton.LeftButton, pos=first)
        self._grab(ring=0.5)
        for step in range(1, frames + 1):
            here = point(start_frac + (end_frac - start_frac) * ease_in_out(step / frames))
            QTest.mouseMove(widget, here)
            self.cursor = local_to_window(widget, here, self.window)
            self._grab()
        QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=point(end_frac))
        self.hold(2)

    def drag_canvas(self, canvas, *, frames: int = 12) -> None:
        """Turn the volume the way a user turns it: press and drag diagonally.

        Diagonal on purpose. A purely horizontal drag spins about one axis and
        leaves a stack viewed down Z looking exactly as flat as before, which
        is the thing this beat exists to show.
        """
        from qtpy.QtCore import Qt, QPoint
        from qtpy.QtTest import QTest
        from qtpy.QtWidgets import QApplication

        # Mostly downward: a tilt about the horizontal axis is what shows a
        # stack's thickness, and this stack is 27 planes against 1430 pixels.
        start = QPoint(int(canvas.width() * 0.45), int(canvas.height() * 0.30))
        span_x, span_y = int(canvas.width() * 0.10), int(canvas.height() * 0.42)
        self.move_to(local_to_window(canvas, start, self.window))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        self._grab(ring=0.5)
        for step in range(1, frames + 1):
            t = ease_in_out(step / frames)
            here = QPoint(start.x() + int(span_x * t), start.y() + int(span_y * t))
            QTest.mouseMove(canvas, here)
            QApplication.processEvents()
            self.cursor = local_to_window(canvas, here, self.window)
            self._grab()
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(start.x() + span_x, start.y() + span_y))
        self.hold(2)

    def drop_file(self, path: Path, landing: tuple[int, int], *, frames: int = 14):
        """Carry ``path`` in from the window's left edge and drop it at ``landing``.

        Window coordinates. No OS pointer and no OS drag: the events a real drop
        delivers are built here, a drag enter as the pointer crosses onto the
        target, drag moves while it travels and then the drop, each carrying the
        file's URL as mime data, and posted to the widget a real drop would
        reach. Returns that widget so the caller can check it is the one a user
        drops on. The pointer starts over the layer controls, outside the canvas.
        """
        from qtpy.QtGui import QDropEvent, QDragMoveEvent, QDragEnterEvent
        from qtpy.QtCore import Qt, QUrl, QPoint, QPointF, QMimeData
        from qtpy.QtWidgets import QApplication

        target = _drop_target(self.window, QPoint(*landing))
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        action = Qt.DropAction.CopyAction
        button, modifiers = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

        def on_target(point: tuple[int, int]) -> QPoint:
            return target.mapFrom(self.window, QPoint(*point))

        start = (6, landing[1])
        self.cursor = start
        self.carrying = self._glyph
        self.hold(2)
        entered = False
        for step in range(1, frames + 1):
            t = ease_in_out(step / frames)
            self.cursor = (round(start[0] + (landing[0] - start[0]) * t), round(start[1] + (landing[1] - start[1]) * t))
            local = on_target(self.cursor)
            if target.rect().contains(local):
                if not entered:
                    event = QDragEnterEvent(local, action, mime, button, modifiers)
                    QApplication.sendEvent(target, event)
                    if not event.isAccepted():
                        raise RuntimeError(f"{type(target).__name__} did not accept the drag")
                    entered = True
                    self.mark("drag enters")
                else:
                    QApplication.sendEvent(target, QDragMoveEvent(local, action, mime, button, modifiers))
            self._grab()
        if not entered:
            raise RuntimeError("the pointer never crossed onto the drop target")
        self.mark("drop")
        self._grab(ring=1 / CLICK_RING_FRAMES)
        self.carrying = None
        # Synchronous: napari opens the file inside its handler, so the frame
        # after this one already shows the pixels.
        QApplication.sendEvent(target, QDropEvent(QPointF(on_target(landing)), action, mime, button, modifiers))
        for step in range(1, CLICK_RING_FRAMES):
            self._grab(ring=(step + 1) / CLICK_RING_FRAMES)
        return target

    def scroll_into_view(self, area, target, *, steps: int = 30, notch: int = 60) -> None:
        """Wheel ``area`` until ``target`` is in view, pointer over the panel.

        Real wheel events to the viewport, a fraction of a notch per frame, so
        the panel visibly scrolls rather than jumping.
        """
        from qtpy.QtGui import QWheelEvent
        from qtpy.QtCore import Qt, QPoint, QPointF
        from qtpy.QtWidgets import QApplication

        viewport = area.viewport()
        centre = QPoint(viewport.width() // 2, viewport.height() // 2)
        self.move_to(local_to_window(viewport, centre, self.window))
        for _ in range(steps):
            top = target.mapTo(viewport, QPoint(0, 0)).y()
            if top >= 8 and top + target.height() <= viewport.height() - 8:
                break
            event = QWheelEvent(
                QPointF(centre),
                QPointF(viewport.mapToGlobal(centre)),
                QPoint(0, 0),
                QPoint(0, notch if top < 8 else -notch),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(viewport, event)
            self._grab()
        self.hold(1)

    def answer_next_modal(self, *, timeout_s: float = 60.0) -> None:
        """Press the affirmative button of the next modal dialog, on camera.

        The loader asks before an update that would take more than half of
        free memory. Whether that happens depends on the machine, so the
        recorder watches for it rather than assuming either way. Polled from a
        timer, because a modal runs its own event loop and nothing after the
        click that raised it runs until the dialog is answered.
        """
        from qtpy.QtCore import Qt, QPoint, QTimer
        from qtpy.QtTest import QTest
        from qtpy.QtWidgets import QMessageBox, QApplication

        deadline = time.monotonic() + timeout_s

        def poll() -> None:
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox) and dialog.isVisible():
                button = dialog.button(QMessageBox.StandardButton.Yes) or dialog.button(QMessageBox.StandardButton.Ok)
                if button is None:
                    button = dialog.defaultButton()
                self.hold(4)
                self.beats.setdefault("confirmation", len(self.frames))
                self.move_to(local_to_window(button, QPoint(button.width() // 2, button.height() // 2), self.window))
                self.click()
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                return
            if time.monotonic() < deadline:
                QTimer.singleShot(50, poll)

        QTimer.singleShot(50, poll)

    def write_gif(self, out_path: Path) -> float:
        """Encode with a generated palette. The default quantiser bands badly."""
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg is not on PATH -- install it and re-run")
        raw = out_path.with_suffix(".raw")
        height, width = self.frames[0].shape[:2]
        with raw.open("wb") as handle:
            for frame in self.frames:
                handle.write(frame.astype(np.uint8).tobytes())
        common = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", str(raw),
        ]  # fmt: skip
        palette = out_path.with_name("palette.png")
        subprocess.run([*common, "-vf", f"scale={WIDTH}:-1:flags=lanczos,palettegen", str(palette)], check=True)
        filters = f"scale={WIDTH}:-1:flags=lanczos[v];[v][1:v]paletteuse"
        subprocess.run([*common, "-i", str(palette), "-lavfi", filters, str(out_path)], check=True)
        raw.unlink()
        palette.unlink()
        size_mb = out_path.stat().st_size / 1024**2
        print(f"wrote {out_path} ({len(self.frames)} frames, {len(self.frames) / FPS:.1f} s, {size_mb:.2f} MB)")
        return size_mb


# ---------------------------------------------------------------------------
# The sample.
#
# One member of one public Zenodo archive. The archive is 23.5 GB and is
# never downloaded: the member's compressed bytes are fetched by HTTP Range
# from the offset recorded below and inflated locally. Zenodo files are
# immutable per record version, which is what makes pinning an offset safe. The
# local header's name is still checked before a byte of data is read.
#
# Chosen because it has several positions, several channels, a Z stack whose
# step is three times the pixel size, and is the smallest such file in the
# record. Licence and citation are in docs/SAMPLE_DATA.md.
SAMPLE_RECORD = 5229988
SAMPLE_ARCHIVE = "Antibodies_FPTest.zip"
SAMPLE_URL = f"https://zenodo.org/records/{SAMPLE_RECORD}/files/{SAMPLE_ARCHIVE}?download=1"
SAMPLE_MEMBER = "S2P_S5P_Controls_9Aug2021/ABComboA_Ctrl/StainingA_SphereCtrl_006.nd2"
SAMPLE_FILE = "StainingA_SphereCtrl_006.nd2"
SAMPLE_LOCAL_HEADER_OFFSET = 13_228_910_368
SAMPLE_COMPRESSED_SIZE = 509_503_721
SAMPLE_SIZE = 1_281_073_152
SAMPLE_CRC32 = 957_027_151
SAMPLE_SHA256 = "280d4e49dfda95266921f773b968d2301d37286cfa241599f37e414afddf9f1d"

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / ".data" / "napari-nd2"

#: Where the recording OPENS the sample from. The panel shows the path it was
#: given, and .data lives inside the checkout, whose path carries the
#: developer's username. The verified bytes are staged at a neutral path and
#: verified again there.
STAGE_DIR = (Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())) / "napari-nd2-demo"

_CHUNK = 1 << 20


def _sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _verify(path: Path) -> None:
    """Raise unless ``path`` is byte-for-byte the pinned sample. Fails closed."""
    got_sha, got_size = _sha256_and_size(path)
    if got_size != SAMPLE_SIZE or got_sha != SAMPLE_SHA256:
        raise SystemExit(
            f"REFUSING: {path.name} is not the pinned sample.\n"
            f"  expected {SAMPLE_SIZE} bytes, sha256 {SAMPLE_SHA256}\n"
            f"  found    {got_size} bytes, sha256 {got_sha}\n"
            f"Delete it and run again to re-fetch."
        )


def _range(url: str, start: int, end: int, timeout: float = 120.0):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    response = urllib.request.urlopen(request, timeout=timeout)
    if response.status != 206:
        raise OSError(f"{url} did not honour a Range request (HTTP {response.status})")
    return response


def _fetch_compressed(part: Path) -> None:
    """Fetch the member's deflate stream into ``part``, resuming what is there."""
    with _range(SAMPLE_URL, SAMPLE_LOCAL_HEADER_OFFSET, SAMPLE_LOCAL_HEADER_OFFSET + 29) as response:
        header = response.read(30)
    fields = struct.unpack("<IHHHHHIIIHH", header)
    signature, method, crc, csize, usize, name_len, extra_len = (fields[i] for i in (0, 3, 6, 7, 8, 9, 10))
    if signature != 0x04034B50 or method != 8:
        raise SystemExit("REFUSING: the archive does not have a deflated entry at the pinned offset")
    with _range(SAMPLE_URL, SAMPLE_LOCAL_HEADER_OFFSET + 30, SAMPLE_LOCAL_HEADER_OFFSET + 29 + name_len) as response:
        name = response.read(name_len).decode("utf-8", "replace")
    if name != SAMPLE_MEMBER:
        raise SystemExit(f"REFUSING: the entry at the pinned offset is {name!r}, not {SAMPLE_MEMBER!r}")
    if (crc, csize, usize) != (SAMPLE_CRC32, SAMPLE_COMPRESSED_SIZE, SAMPLE_SIZE):
        raise SystemExit("REFUSING: the entry's recorded size or CRC differs from the pinned sample")
    data_start = SAMPLE_LOCAL_HEADER_OFFSET + 30 + name_len + extra_len

    have = part.stat().st_size if part.exists() else 0
    attempts = 0
    started = time.monotonic()
    with part.open("ab") as handle:
        while have < SAMPLE_COMPRESSED_SIZE:
            try:
                with _range(SAMPLE_URL, data_start + have, data_start + SAMPLE_COMPRESSED_SIZE - 1) as response:
                    while chunk := response.read(_CHUNK):
                        handle.write(chunk)
                        have += len(chunk)
                        rate = have / 1e6 / max(1e-3, time.monotonic() - started)
                        total = SAMPLE_COMPRESSED_SIZE / 1e6
                        sys.stderr.write(f"\r  {have / 1e6:6.0f} / {total:.0f} MB  {rate:5.1f} MB/s")
                        sys.stderr.flush()
                attempts = 0
            except (OSError, urllib.error.URLError) as exc:
                attempts += 1
                if attempts > 10:
                    raise SystemExit(f"\ngiving up after {attempts} failed attempts: {exc}") from exc
                sys.stderr.write(f"\n  retrying after {type(exc).__name__}: {exc}\n")
                time.sleep(min(30, 2**attempts))
    sys.stderr.write("\n")


def _inflate(part: Path, target: Path) -> None:
    """Inflate the deflate stream into ``target``, checking CRC32, size and SHA-256."""
    decoder = zlib.decompressobj(-15)
    digest = hashlib.sha256()
    crc = 0
    size = 0
    with part.open("rb") as source, target.open("wb") as sink:
        while chunk := source.read(_CHUNK):
            raw = decoder.decompress(chunk)
            sink.write(raw)
            digest.update(raw)
            crc = zlib.crc32(raw, crc)
            size += len(raw)
        raw = decoder.flush()
        sink.write(raw)
        digest.update(raw)
        crc = zlib.crc32(raw, crc)
        size += len(raw)
    if size != SAMPLE_SIZE or crc != SAMPLE_CRC32 or digest.hexdigest() != SAMPLE_SHA256:
        raise SystemExit(
            f"REFUSING: the fetched member does not match the pinned sample "
            f"(size {size}, crc32 {crc}, sha256 {digest.hexdigest()})"
        )


def resolve_sample() -> Path:
    """The verified sample, fetched once if it is not already here.

    The compressed stream lands in a ``.part`` file beside the target and is
    resumed from wherever it stopped. The inflated file is written to a
    temporary name and renamed into place only after every check passed, so an
    interrupted run leaves nothing a later run could mistake for a good file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cached = DATA_DIR / SAMPLE_FILE
    if not cached.exists():
        print(f"fetching {SAMPLE_MEMBER} ({SAMPLE_COMPRESSED_SIZE / 1e6:.0f} MB compressed) from {SAMPLE_URL}")
        part = DATA_DIR / f"{SAMPLE_FILE}.deflate.part"
        _fetch_compressed(part)
        print("  inflating and checking")
        handle, temporary_name = tempfile.mkstemp(dir=DATA_DIR, prefix=f".{SAMPLE_FILE}.", suffix=".part")
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            _inflate(part, temporary)
            temporary.replace(cached)
        finally:
            temporary.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    _verify(cached)

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    staged = STAGE_DIR / SAMPLE_FILE
    if not staged.exists() or _sha256_and_size(staged)[0] != SAMPLE_SHA256:
        shutil.copy2(cached, staged)
    _verify(staged)
    print(f"sample verified: {SAMPLE_SIZE} bytes, sha256 {SAMPLE_SHA256[:16]}...")
    return staged


# ---------------------------------------------------------------------------
# Driving the real controls.


def _outer_scroll_area(widget):
    from qtpy.QtWidgets import QScrollArea

    areas = widget.findChildren(QScrollArea)
    if not areas:
        raise LookupError("the widget has no scroll area -- has the layout changed?")
    return areas[0]


def one_button(widget, label: str, *, enabled: bool = True):
    """Exactly one visible button with this label, or a loud error."""
    from qtpy.QtWidgets import QPushButton

    found = [
        b
        for b in widget.findChildren(QPushButton)
        if b.text().replace("&", "") == label and b.isVisible() and (b.isEnabled() or not enabled)
    ]
    if len(found) != 1:
        every = sorted(b.text().replace("&", "") for b in widget.findChildren(QPushButton))
        raise LookupError(f"expected exactly one visible {label!r} button, found {len(found)}. Buttons: {every}")
    return found[0]


def settle_until(predicate, *, what: str, timeout: float = 300.0) -> None:
    """Spin the Qt event loop until ``predicate`` holds. Never a bare sleep."""
    from qtpy.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out after {timeout:.0f}s waiting for: {what}")
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


def _scale_bar_on(viewer) -> None:
    """Turn the scale bar on, by whichever path this napari has."""
    for get in (lambda: viewer.canvas.overlays.scale_bar, lambda: viewer.scale_bar):
        try:
            bar = get()
        except AttributeError:
            continue
        bar.visible = True
        with contextlib.suppress(Exception):
            bar.colored = True
        return
    raise RuntimeError("no scale bar on this napari -- the coordinate beat would show nothing")


def _viewer_buttons(viewer):
    return viewer.window._qt_viewer.viewerButtons


def _z_slider(viewer):
    """The QSlider of the Z axis, resolved by the layer's axis labels."""
    labels = list(viewer.layers[0].axis_labels)
    axis = viewer.dims.ndim - len(labels) + labels.index("Z")
    return viewer.window._qt_viewer.dims.slider_widgets[axis].slider


def produce(nd2_path: Path, out_dir: Path, gif_path: Path) -> dict:
    """One session, one viewer, one dock: the GIF and both stills."""
    import napari
    from qtpy.QtCore import Qt, QPoint
    from qtpy.QtWidgets import QApplication
    from napari.settings import get_settings

    get_settings().appearance.theme = "dark"
    # Info toasts stack over the scale bar, which the last beat exists to show.
    get_settings().application.gui_notification_level = "warning"

    viewer = napari.Viewer(show=True)
    _scale_bar_on(viewer)
    window = viewer.window._qt_window
    window.resize(WINDOW_W, WINDOW_H)
    QApplication.processEvents()

    import importlib.metadata as md

    import npe2
    import qtpy

    import napari_nd2
    import napari_nd2._widget as widget_module

    facts: dict = {
        "python": sys.version.split()[0],
        "napari": napari.__version__,
        "npe2": npe2.__version__,
        "qt_binding": f"{qtpy.API_NAME} {md.version(qtpy.API_NAME)}",
        "napari_nd2": napari_nd2.__file__,
        "napari_nd2_version": md.version("napari-nd2"),
        "widget_sha256": hashlib.sha256(Path(widget_module.__file__).read_bytes()).hexdigest(),
        "source": str(nd2_path),
        "window_size": [window.width(), window.height()],
        "device_pixel_ratio": float(window.devicePixelRatioF()),
    }
    for key in ("python", "napari", "npe2", "qt_binding", "napari_nd2", "widget_sha256"):
        print(f"  {key:<14} {facts[key]}")
    print(f"  window {window.width()}x{window.height()} dpr {facts['device_pixel_ratio']}")

    rec = Recorder(viewer)
    rec.hold(3)

    # -- 1. The file is dropped on the canvas: the pixels arrive and the dock opens. --
    # The drop default, as documented: the first position, the channels the name
    # rule keeps, in pixel coordinates, and the panel opens filled in for the file.
    canvas = viewer.window._qt_viewer.canvas.native
    landing = local_to_window(canvas, QPoint(canvas.width() // 2, canvas.height() // 2), window)
    with _route_probe() as route:
        rec.mark("drag in")
        target = rec.drop_file(nd2_path, landing, frames=14)
        # An empty viewer shows napari's welcome overlay over the canvas, and a
        # real drop lands on that, which forwards the event to the viewer
        # widget's own handler. A viewer with layers takes the drop directly.
        assert target is viewer.window._qt_viewer or type(target).__name__ == "QtWelcomeWidget", (
            f"the drop went to {type(target).__name__}, which is neither the viewer widget nor its welcome overlay"
        )
        settle_until(lambda: route["dock"], what="the ND2 Loader dock to open from the drop")
    assert route["reader"], "napari opened the file without this plugin's reader"
    reader_stack, dock_stack = route["reader"][0]["stack"], route["dock"][0]["stack"]
    # The proof that the route is the user's: napari's own QtViewer.dropEvent is
    # on the stack that reached the reader, whichever widget took the drop.
    assert "qt_viewer.py:dropEvent" in reader_stack, (
        f"the reader was not reached from napari's drop handler: {reader_stack}"
    )
    assert Path(route["reader"][0]["path"]).samefile(nd2_path), route["reader"][0]["path"]
    assert "_bridge.py:_open_now" in dock_stack, f"the dock did not open from the bridge: {dock_stack}"
    facts["drop_route"] = {
        "target": f"{type(target).__module__}.{type(target).__name__}",
        "reader_called_from": reader_stack[reader_stack.index("qt_viewer.py:dropEvent") :],
        "dock_opened_from": dock_stack[-3:],
    }
    rec.mark("dock opens")
    # What napari built for the drop: the same call the bridge made, which hands
    # back the existing dock rather than a second one. The width is the one
    # layout choice made here, wide enough that no line in the panel wraps
    # awkwardly. A user drags the splitter for the same effect.
    dock, widget = viewer.window.add_plugin_dock_widget("napari-nd2")
    window.resizeDocks([dock], [DOCK_W], Qt.Orientation.Horizontal)
    QApplication.processEvents()
    facts["dock_width"] = dock.width()
    scroll_area = _outer_scroll_area(widget)
    settle_until(lambda: widget._channel_checkboxes, what="the panel to describe the dropped file")
    rec.mark("metadata")
    channel_names = [b.text() for b in widget._channel_checkboxes]
    position_names = [b.text() for b in widget._position_checkboxes]
    dropped = sorted(layer.name for layer in viewer.layers)
    stem = nd2_path.stem
    # The TICKED labels, not every label. The panel lists every channel the file
    # has and ticks the ones that were loaded, and the drop default leaves out a
    # channel whose whole name is blank or black. This file has two called Black,
    # so a drop of it is two layers out of four names, and the panel says which.
    loaded_labels = [b.text() for b in widget._channel_checkboxes if b.isChecked()]
    assert dropped == sorted(f"{stem}_{name}" for name in loaded_labels), dropped
    skipped_labels = [b.text() for b in widget._channel_checkboxes if not b.isChecked()]
    assert skipped_labels == ["Black [C0]", "Black [C2]"], skipped_labels
    facts["dropped_channels"] = loaded_labels
    facts["skipped_channels"] = skipped_labels
    facts["render_top_after_drop"] = viewer.layers[-1].name
    assert "Black" not in viewer.layers[-1].name, f"the drop landed on {viewer.layers[-1].name}"
    print(f"  left out by the drop default: {skipped_labels}")
    print(f"  on top of the stack: {viewer.layers[-1].name}")
    ticked = [b.text() for b in widget._position_checkboxes if b.isChecked()]
    assert ticked == position_names[:1], f"a drop ticks the first position, not {ticked}"
    assert Path(widget._file_edit.text()).samefile(nd2_path), widget._file_edit.text()
    print(f"  dropped: {dropped}")
    print(f"  described: channels {channel_names}, positions {position_names}")
    print(f"  memory line: {widget._strategy_label.text()!r}")
    rec.hold(6)

    # -- 2. A second position. Nothing is unticked here, and that is the point:
    # the drop already left the two channels named Black out, so the only
    # difference to apply is the position. The line under the button says so.
    summary_before = widget._summary_label.text()
    verdict_before = widget._strategy_label.text()
    rec.mark("position ticked")
    rec.click_widget(widget._position_checkboxes[1], settle=3, at_indicator=True)
    assert widget._summary_label.text() != summary_before, "ticking a position must change the summary"
    print(f"  after pos1: summary {widget._summary_label.text()!r}")
    print(f"  after pos1: verdict {widget._strategy_label.text()!r}")
    facts["verdict_changed_on_position"] = widget._strategy_label.text() != verdict_before
    wanted = [b.text() for b in widget._channel_checkboxes if b.isChecked()]
    print(f"  channels ticked: {wanted}")
    # The difference is additive, which is the thing this beat exists to show.
    # The sentence omits a count that is zero, so an absent "to remove" is what
    # zero removals look like.
    difference = widget._update_preview_label.text()
    facts["difference_line"] = difference
    assert f"{len(wanted)} to add" in difference, difference
    assert "to remove" not in difference, f"the drop should have left nothing to remove: {difference}"
    print(f"  difference: {difference!r}")
    rec.hold(3)

    panel_png = out_dir / "screenshot-panel.png"
    inner = scroll_area.widget()
    inner.resize(inner.width(), max(inner.sizeHint().height(), inner.height()))
    QApplication.processEvents()
    _write_png(_qimage_to_array(inner.grab().toImage()), panel_png)
    facts["panel_png_frame"] = len(rec.frames) - 1

    # -- 3. Update, as a difference, and here the difference is only additive:
    # the second position's mCherry and Cy5 arrive and the two layers already
    # loaded are untouched. Nothing is removed, because nothing was unticked.
    update = one_button(widget, "Update")
    rec.scroll_into_view(scroll_area, update, notch=120)
    rec.mark("update pressed")
    rec.answer_next_modal()
    kept = [layer for layer in viewer.layers if any(w in layer.name for w in wanted)]
    ticked = [b.text() for b in widget._position_checkboxes if b.isChecked()]
    expected = len(wanted) * len(ticked)
    added = f"_{ticked[1]}_"

    def settled() -> bool:
        names = [layer.name for layer in viewer.layers]
        return (
            len(names) == expected
            and all(any(w in n for w in wanted) for n in names)
            and sum(added in n for n in names) == len(wanted)
        )

    rec.click_widget(one_button(widget, "Update"), settle=2)
    settle_until(settled, what=f"{expected} layers: the second position added, the first two untouched")
    names = [layer.name for layer in viewer.layers]
    assert all(layer in viewer.layers for layer in kept), "a kept layer was rebuilt rather than left alone"
    print(f"  after Update: {names}")
    rec.mark("layers loaded")
    rec.hold(5)

    # -- 4. Grid mode, so the positions sit side by side. ----------------------
    rec.mark("grid")
    rec.click_widget(_viewer_buttons(viewer).gridViewButton, settle=3)
    assert viewer.grid.enabled, "grid mode must be on"
    rec.hold(3)

    # -- 5. Through the stack. -------------------------------------------------
    rec.mark("z slider")
    slider = _z_slider(viewer)
    rec.drag_widget(slider, 0.15, 0.85, frames=14)

    # -- 6. 3D, and a turn. ----------------------------------------------------
    rec.mark("3d")
    rec.click_widget(_viewer_buttons(viewer).ndisplayButton, settle=2)
    settle_until(lambda: viewer.dims.ndisplay == 3, what="3D display")
    rec.hold(4)
    rec.mark("rotate")
    rec.drag_canvas(viewer.window._qt_viewer.canvas.native, frames=12)

    # -- 7. Microns. The stack stretches along Z and the ruler changes unit. ---
    scales_before = [tuple(float(v) for v in layer.scale) for layer in viewer.layers]
    um = one_button(widget, "µm")
    rec.scroll_into_view(scroll_area, um, notch=120)
    rec.mark("um pressed")
    rec.click_widget(one_button(widget, "µm"), settle=3)
    settle_until(
        lambda: all(tuple(float(v) for v in layer.scale) != (1.0,) * layer.ndim for layer in viewer.layers),
        what="every layer to move to the physical scale",
    )
    scales_after = [tuple(float(v) for v in layer.scale) for layer in viewer.layers]
    assert len(set(scales_after)) == 1, f"the group must move together, got {scales_after}"
    z_stretch = scales_after[0][0] / scales_after[0][-1]
    print(f"  µm: scale {scales_after[0]} (Z is {z_stretch:.2f} x XY)")
    facts["scale_um"] = list(scales_after[0])
    facts["z_stretch"] = round(z_stretch, 3)
    facts["scales_before"] = [list(s) for s in scales_before][:1]
    rec.mark("end hold")
    rec.hold(12)

    loaded_png = out_dir / "screenshot-loaded.png"
    _write_png(np.asarray(viewer.window.screenshot(canvas_only=False, flash=False))[..., :3], loaded_png)
    facts["loaded_png_frame"] = len(rec.frames) - 1
    facts["state_line"] = widget._layer_state_label.text()
    facts["layer_names"] = names

    size_mb = rec.write_gif(gif_path)
    facts["frames"] = len(rec.frames)
    facts["fps"] = FPS
    facts["duration_s"] = round(len(rec.frames) / FPS, 2)
    facts["gif_mb"] = round(size_mb, 3)
    facts["beats"] = rec.beats
    viewer.close()
    return facts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, help="record your own ND2 instead of the public sample")
    parser.add_argument("-o", "--output", type=Path, default=REPO / "docs" / "demo.gif")
    parser.add_argument("--facts", type=Path, help="also write the recorded facts as JSON here")
    args = parser.parse_args(argv)

    if args.input is None:
        nd2_file = resolve_sample()
    else:
        nd2_file = args.input
        if not nd2_file.is_file():
            parser.error(f"not a file: {nd2_file}")
        print("NOTE: --input puts YOUR path in the panel's file field, and it will be visible in the recording.")

    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    facts = produce(nd2_file, out_dir, args.output)
    text = json.dumps(facts, indent=2, default=str)
    print("\n" + text)
    if args.facts:
        args.facts.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
