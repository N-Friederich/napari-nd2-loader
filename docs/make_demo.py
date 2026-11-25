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
import atexit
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

# Isolate napari's settings file when the caller did not specify one, so
# recording demo media never mutates the user's real settings.yaml.
if "NAPARI_CONFIG" not in os.environ:
    _DEMO_CFG_DIR = tempfile.mkdtemp(prefix="napari-nd2-loader-demo-cfg-")
    os.environ["NAPARI_CONFIG"] = str(Path(_DEMO_CFG_DIR) / "settings.yaml")
    atexit.register(shutil.rmtree, _DEMO_CFG_DIR, ignore_errors=True)

# Recording geometry. The window is WINDOW_W x WINDOW_H so both the canvas and
# the ND2 Loader dock remain fully visible in every frame, and the GIF is scaled
# to WIDTH keeping aspect ratio (legible at ~880 px README width, < 5 MB).
WINDOW_W, WINDOW_H = 1360, 860
WIDTH = 880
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


def draw_cursor(frame: np.ndarray, x: int, y: int, *, ring: float = 0.0, scale: float = 1.0) -> None:
    """Draw an arrow pointer into ``frame`` at ``(x, y)``, in place.

    A click is a brief expanding ring rather than a colour change, because a
    colour change is easy to miss at 10 fps and a ring is not. ``scale`` tracks
    the screenshot-to-logical pixel ratio (2.0 on Retina displays) so the
    pointer stays crisp and lands exactly on the widget being clicked.
    """
    height, width = frame.shape[:2]
    s = max(1.0, float(scale))

    if ring > 0.0:
        radius = int((8 + 18 * ring) * s)
        half_band = 2.0 * s
        alpha = 1.0 - ring
        yy, xx = np.ogrid[:height, :width]
        distance = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        band = np.abs(distance - radius) < half_band
        frame[band] = (frame[band] * (1 - alpha) + np.array(CURSOR_RGB) * alpha).astype(frame.dtype)

    # A filled triangle, outlined so it stays visible on both light and dark.
    rows = round(22 * s)
    border = max(2, round(2 * s))
    for row in range(rows):
        yp = y + row
        if not (0 <= yp < height):
            continue
        span = max(1, int(row * 0.62))
        for col in range(span):
            xp = x + col
            if 0 <= xp < width:
                edge = col < border or col >= span - border or row >= rows - border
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

    import napari_nd2_loader._bridge as bridge
    import napari_nd2_loader._reader as reader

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
        # window.screenshot() returns physical pixels (e.g. 2x on Retina) while
        # self.cursor is in logical window pixels. Scale cursor + glyph to match.
        shot_ratio = frame.shape[1] / max(1, self.window.width())
        cx = round(self.cursor[0] * shot_ratio)
        cy = round(self.cursor[1] * shot_ratio)
        draw_cursor(frame, cx, cy, ring=ring, scale=shot_ratio)
        if self.carrying is not None:
            glyph = self.carrying
            if abs(shot_ratio - 1.0) > 1e-3:
                gh, gw = glyph.shape[:2]
                glyph = _resize_nearest(glyph, max(1, round(gh * shot_ratio)), max(1, round(gw * shot_ratio)))
            _paste_alpha(frame, glyph, cy + round(16 * shot_ratio), cx + round(14 * shot_ratio))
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
        if start == target:
            return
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

    def drag_canvas(self, canvas, *, frames: int = 12, on_frame=None) -> None:
        """Turn the volume the way a user turns it: press and drag diagonally.

        Diagonal on purpose. A purely horizontal drag spins about one axis and
        leaves a stack viewed down Z looking exactly as flat as before, which
        is the thing this beat exists to show.
        """
        from qtpy.QtCore import Qt, QPoint
        from qtpy.QtTest import QTest
        from qtpy.QtWidgets import QApplication

        # Oblique ~50-degree tilt: shows both the true physical Z thickness and
        # the fluorescent nuclei inside each stack rather than turning edge-on.
        start = QPoint(int(canvas.width() * 0.46), int(canvas.height() * 0.36))
        span_x, span_y = int(canvas.width() * 0.10), int(canvas.height() * 0.21)
        self.move_to(local_to_window(canvas, start, self.window))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        self._grab(ring=0.5)
        if on_frame is not None:
            on_frame("tilt_press")
        for step in range(1, frames + 1):
            t = ease_in_out(step / frames)
            here = QPoint(start.x() + int(span_x * t), start.y() + int(span_y * t))
            QTest.mouseMove(canvas, here)
            QApplication.processEvents()
            self.cursor = local_to_window(canvas, here, self.window)
            self._grab()
            if on_frame is not None:
                on_frame(f"tilt_{step:02d}")
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(start.x() + span_x, start.y() + span_y))
        for hold_i in range(2):
            self._grab()
            if on_frame is not None:
                on_frame(f"tilt_release_{hold_i}")

    def wheel_zoom_canvas(self, canvas, *, steps: int = 8, notch: int = -60, on_frame=None) -> dict[str, float]:
        """Zoom the 3D canvas via real mouse-wheel events with the pointer visible on canvas.

        Every step posts a genuine ``QWheelEvent`` to ``canvas`` and grabs a frame,
        so the viewer sees the user scroll out before tilting rather than mutating
        ``viewer.camera.zoom`` behind the scenes.
        """
        from qtpy.QtGui import QWheelEvent
        from qtpy.QtCore import Qt, QPoint, QPointF
        from qtpy.QtWidgets import QApplication

        zoom_before = float(self.viewer.camera.zoom)
        where = QPoint(int(canvas.width() * 0.46), int(canvas.height() * 0.36))
        self.move_to(local_to_window(canvas, where, self.window))
        for step in range(steps):
            event = QWheelEvent(
                QPointF(where),
                QPointF(canvas.mapToGlobal(where)),
                QPoint(0, 0),
                QPoint(0, notch),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(canvas, event)
            QApplication.processEvents()
            # Brief subtle ring on every second notch so the wheel gesture reads clearly at 10 fps.
            self._grab(ring=0.35 if step % 2 == 0 else 0.0)
            if on_frame is not None:
                on_frame(f"wheel_{step:02d}")
        for hold_i in range(2):
            self._grab()
            if on_frame is not None:
                on_frame(f"wheel_hold_{hold_i}")
        zoom_after = float(self.viewer.camera.zoom)
        if notch < 0 and not (zoom_after < zoom_before * 0.95):
            raise AssertionError(f"wheel_zoom_canvas did not zoom out: {zoom_before:.4f} -> {zoom_after:.4f}")
        return {"zoom_before": round(zoom_before, 4), "zoom_after": round(zoom_after, 4)}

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

    def _write_raw(self, raw: Path) -> tuple[int, int]:
        height, width = self.frames[0].shape[:2]
        with raw.open("wb") as handle:
            for frame in self.frames:
                handle.write(frame.astype(np.uint8).tobytes())
        return width, height

    def write_gif(self, out_path: Path) -> float:
        """Encode with a generated palette optimised for UI sharpness and small size."""
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg is not on PATH -- install it and re-run")
        raw = out_path.with_suffix(".raw")
        width, height = self._write_raw(raw)
        common = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", str(raw),
        ]  # fmt: skip
        palette = out_path.with_name("palette.png")
        subprocess.run(
            [*common, "-vf", f"scale={WIDTH}:-1:flags=lanczos,palettegen=stats_mode=diff", str(palette)],
            check=True,
        )
        filters = f"scale={WIDTH}:-1:flags=lanczos[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
        subprocess.run([*common, "-i", str(palette), "-lavfi", filters, str(out_path)], check=True)
        raw.unlink()
        palette.unlink()
        size_mb = out_path.stat().st_size / 1024**2
        print(f"wrote {out_path} ({len(self.frames)} frames, {len(self.frames) / FPS:.1f} s, {size_mb:.2f} MB)")
        return size_mb

    def write_mp4(self, out_path: Path) -> float:
        """Encode the same frames as H.264 MP4 at full window resolution for talks."""
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg is not on PATH -- install it and re-run")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw = out_path.with_suffix(".raw")
        width, height = self._write_raw(raw)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", str(raw),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(out_path),
            ],
            check=True,
        )  # fmt: skip
        raw.unlink()
        size_mb = out_path.stat().st_size / 1024**2
        print(f"wrote {out_path} ({len(self.frames)} frames, {len(self.frames) / FPS:.1f} s, {size_mb:.2f} MB)")
        return size_mb

    def write_contact_sheet(self, out_path: Path, tiles: list[tuple[str, int]]) -> None:
        """Compose one labelled frame per beat into a 3 x 2 contact sheet PNG."""
        from qtpy.QtGui import QFont, QColor, QImage, QPainter
        from qtpy.QtCore import Qt, QRect

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cols = 3
        rows = (len(tiles) + cols - 1) // cols
        cell_w, cell_h, bar_h, pad = 600, 450, 34, 12
        sheet_w = cols * cell_w + (cols + 1) * pad
        sheet_h = rows * (cell_h + bar_h) + (rows + 1) * pad

        canvas = QImage(sheet_w, sheet_h, QImage.Format.Format_RGB888)
        canvas.fill(QColor(22, 24, 28))
        painter = QPainter(canvas)
        font = QFont()
        font.setPixelSize(16)
        font.setBold(True)
        painter.setFont(font)

        for idx, (label, frame_index) in enumerate(tiles):
            row, col = divmod(idx, cols)
            x0 = pad + col * (cell_w + pad)
            y0 = pad + row * (cell_h + bar_h + pad)
            painter.fillRect(QRect(x0, y0, cell_w, bar_h), QColor(38, 42, 50))
            painter.setPen(QColor(240, 244, 248))
            clamped = max(0, min(len(self.frames) - 1, frame_index))
            stamp = f"{label}  (t={clamped / FPS:.1f}s)"
            painter.drawText(QRect(x0 + 10, y0, cell_w - 20, bar_h), Qt.AlignmentFlag.AlignVCenter, stamp)

            frame = np.ascontiguousarray(self.frames[clamped][..., :3], dtype=np.uint8)
            fh, fw = frame.shape[:2]
            src = QImage(frame.data, fw, fh, 3 * fw, QImage.Format.Format_RGB888).copy()
            scaled = src.scaled(
                cell_w,
                cell_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            dx = x0 + (cell_w - scaled.width()) // 2
            dy = y0 + bar_h + (cell_h - scaled.height()) // 2
            painter.drawImage(dx, dy, scaled)

        painter.end()
        canvas.save(str(out_path))
        print(f"wrote {out_path} ({len(tiles)} beats, {sheet_w}x{sheet_h})")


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
DATA_DIR = REPO / ".data" / "napari-nd2-loader"

#: Where the recording OPENS the sample from. The panel shows the path it was
#: given, and .data lives inside the checkout, whose path carries the
#: developer's username. The verified bytes are staged at a neutral path and
#: verified again there.
STAGE_DIR = (Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())) / "napari-nd2-loader-demo"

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


def _viewer_grid(viewer):
    canvas = getattr(viewer, "canvas", None)
    grid = getattr(canvas, "grid", None) if canvas is not None else None
    return grid if grid is not None else viewer.grid


def _assert_canvas_nonempty(viewer, beat: str, *, min_lit_fraction: float = 0.02) -> float:
    """Assert the live GL canvas actually rendered non-blank pixels after ``beat``."""
    from qtpy.QtWidgets import QApplication

    QApplication.processEvents()
    shot = np.asarray(viewer.window.screenshot(canvas_only=True, flash=False))[..., :3]
    if shot.size == 0:
        raise AssertionError(f"{beat}: empty canvas screenshot")
    lit_fraction = float((shot.max(axis=2) > 20).mean())
    if lit_fraction < min_lit_fraction:
        raise AssertionError(f"{beat}: canvas looks blank (lit fraction {lit_fraction:.5f} < {min_lit_fraction:.4f})")
    return round(lit_fraction, 4)


def _assert_dual_colour_visible(viewer, beat: str) -> dict[str, int]:
    """Assert both magenta (mCherry) and cyan (Cy5) foreground signal are visible at 880 px scale."""
    from qtpy.QtGui import QImage
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    QApplication.processEvents()
    shot = np.ascontiguousarray(
        np.asarray(viewer.window.screenshot(canvas_only=True, flash=False))[..., :3], dtype=np.uint8
    )
    dpr = float(viewer.window._qt_window.devicePixelRatioF()) or 1.0
    scale = WIDTH / max(1.0, WINDOW_W * dpr)
    h, w = shot.shape[:2]
    target_w = max(1, round(w * scale))
    target_h = max(1, round(h * scale))
    qimg = QImage(shot.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    scaled = qimg.scaled(
        target_w,
        target_h,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    small = _qimage_to_array(scaled).astype(np.int16)
    bg = np.array([0, 0, 0], dtype=np.int16)
    r, g, b = small[..., 0] - bg[0], small[..., 1] - bg[1], small[..., 2] - bg[2]
    magenta = int(((r > 40) & (b > 40) & ((r - g) > 35)).sum())
    cyan = int(((g > 40) & (b > 40) & ((g - r) > 35)).sum())
    bright_cyan = int(((g > 80) & (b > 80) & ((g - r) > 35)).sum())
    if magenta < 400 or cyan < 400 or bright_cyan < 400:
        raise AssertionError(
            f"{beat}: both foreground colours must be clearly visible at 880 px "
            f"(magenta={magenta}, cyan={cyan}, bright_cyan={bright_cyan})"
        )
    return {
        "magenta_px": magenta,
        "cyan_px": cyan,
        "bright_cyan_px": bright_cyan,
        "canvas_scaled_px": [target_w, target_h],
    }


def _tile_edge_metrics(viewer, *, border_px: int = 8, outer_px: int = 2) -> tuple[list[float], list[int]]:
    """Measure tile border lit fraction (``border_px``) and outermost ``outer_px`` lit pixel count."""
    from qtpy.QtWidgets import QApplication

    QApplication.processEvents()
    shot = np.asarray(viewer.window.screenshot(canvas_only=True, flash=False))[..., :3].astype(np.int16)
    bg = np.array([0, 0, 0], dtype=np.int16)
    lit = np.any(np.abs(shot - bg) > 18, axis=-1)
    dpr = float(viewer.window._qt_window.devicePixelRatioF()) or 1.0
    scale_bar_pad = round(140 * dpr)
    grid = _viewer_grid(viewer)
    try:
        rows, cols = (int(v) for v in grid.actual_shape(list(viewer.layers)))
    except TypeError:
        rows, cols = (int(v) for v in grid.actual_shape(len(viewer.layers)))
    h, w = lit.shape
    fracs: list[float] = []
    outer_counts: list[int] = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * h // rows, (r + 1) * h // rows
            x0, x1 = c * w // cols, (c + 1) * w // cols
            tile = lit[y0:y1, x0:x1]
            # Exclude bottom-right corner strip only on the last tile where napari draws the scale bar.
            bot_end = max(1, tile.shape[1] - scale_bar_pad) if (r == rows - 1 and c == cols - 1) else tile.shape[1]
            top = tile[:border_px, :]
            bot = tile[-border_px:, :bot_end]
            left = tile[:, :border_px]
            right = tile[:, -border_px:]
            edge_lit = int(top.sum() + bot.sum() + left.sum() + right.sum())
            edge_total = int(top.size + bot.size + left.size + right.size)
            fracs.append(round(edge_lit / max(1, edge_total), 4))

            o_top = tile[:outer_px, :]
            o_bot = tile[-outer_px:, :bot_end]
            o_left = tile[:, :outer_px]
            o_right = tile[:, -outer_px:]
            outer_counts.append(int(o_top.sum() + o_bot.sum() + o_left.sum() + o_right.sum()))
    return fracs, outer_counts


def _tile_edge_clip_fractions(viewer, *, border_px: int = 8) -> list[float]:
    """Fraction of lit pixels touching the outer border of each gallery tile."""
    fracs, _ = _tile_edge_metrics(viewer, border_px=border_px)
    return fracs


def _assert_gallery_uncropped(
    viewer, beat: str, *, max_edge_lit: float = 0.02, max_outer_px: int | None = None
) -> list[float]:
    """Assert no gallery tile is cropped against its tile edge."""
    fracs, outer = _tile_edge_metrics(viewer)
    if any(f > max_edge_lit for f in fracs):
        raise AssertionError(f"{beat}: gallery tile cropped at edge (edge lit fractions={fracs}, outer_px={outer})")
    if max_outer_px is not None and any(cnt > max_outer_px for cnt in outer):
        raise AssertionError(
            f"{beat}: gallery tile touched outermost 2 px edge (outer_px={outer} > {max_outer_px}, fracs={fracs})"
        )
    return fracs


def produce(
    nd2_path: Path,
    out_dir: Path,
    gif_path: Path,
    *,
    mp4_path: Path | None = None,
    contact_sheet_path: Path | None = None,
) -> dict:
    """One session, one viewer, one dock: six-beat GIF, optional MP4/contact sheet, and stills."""
    import nd2
    import napari
    from qtpy.QtCore import Qt, QPoint
    from qtpy.QtWidgets import QApplication
    from napari.settings import get_settings

    get_settings().appearance.theme = "dark"

    viewer = napari.Viewer(show=True)
    _scale_bar_on(viewer)
    window = viewer.window._qt_window
    window.resize(WINDOW_W, WINDOW_H)
    QApplication.processEvents()

    import importlib.metadata as md

    import npe2
    import qtpy

    import napari_nd2_loader
    import napari_nd2_loader._widget as widget_module

    git_commit = None
    git_dirty = None
    with contextlib.suppress(Exception):
        rev = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        git_commit = rev.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        git_dirty = bool(st.stdout.strip())

    facts: dict = {
        "python": sys.version.split()[0],
        "napari": napari.__version__,
        "npe2": npe2.__version__,
        "qt_binding": f"{qtpy.API_NAME} {md.version(qtpy.API_NAME)}",
        "napari_nd2_loader": napari_nd2_loader.__file__,
        "napari_nd2_loader_version": md.version("napari-nd2-loader"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "widget_sha256": hashlib.sha256(Path(widget_module.__file__).read_bytes()).hexdigest(),
        "source": str(nd2_path),
        "window_size": [window.width(), window.height()],
        "device_pixel_ratio": float(window.devicePixelRatioF()),
        "canvas_lit_fraction": {},
    }
    for key in ("python", "napari", "npe2", "qt_binding", "napari_nd2_loader", "widget_sha256"):
        print(f"  {key:<14} {facts[key]}")
    print(f"  window {window.width()}x{window.height()} dpr {facts['device_pixel_ratio']}")

    rec = Recorder(viewer)
    rec.hold(8)

    # -- Beat 1: Drag .nd2 onto the canvas. First position loads, Black channels
    # stay unticked, and the ND2 Loader dock opens filled in for the file. ----
    canvas = viewer.window._qt_viewer.canvas.native
    landing = local_to_window(canvas, QPoint(canvas.width() // 2, canvas.height() // 2), window)
    with _route_probe() as route:
        rec.mark("beat1_drag_start")
        target = rec.drop_file(nd2_path, landing, frames=24)
        assert target is viewer.window._qt_viewer or type(target).__name__ == "QtWelcomeWidget", (
            f"the drop went to {type(target).__name__}, which is neither the viewer widget nor its welcome overlay"
        )
        settle_until(lambda: route["dock"], what="the ND2 Loader dock to open from the drop")
    assert route["reader"], "napari opened the file without this plugin's reader"
    reader_stack, dock_stack = route["reader"][0]["stack"], route["dock"][0]["stack"]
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
    dock, widget = viewer.window.add_plugin_dock_widget("napari-nd2-loader")
    window.resizeDocks([dock], [DOCK_W], Qt.Orientation.Horizontal)
    QApplication.processEvents()
    facts["dock_width"] = dock.width()
    scroll_area = _outer_scroll_area(widget)
    settle_until(lambda: widget._channel_checkboxes, what="the panel to describe the dropped file")

    position_names = [b.text() for b in widget._position_checkboxes]
    dropped = sorted(layer.name for layer in viewer.layers)
    stem = nd2_path.stem
    loaded_labels = [b.text() for b in widget._channel_checkboxes if b.isChecked()]
    assert dropped == sorted(f"{stem}_{name}" for name in loaded_labels), dropped
    skipped_labels = [b.text() for b in widget._channel_checkboxes if not b.isChecked()]
    assert skipped_labels == ["Black [C0]", "Black [C2]"], skipped_labels
    assert "Black" not in viewer.layers[-1].name, f"the drop landed on {viewer.layers[-1].name}"
    ticked = [b.text() for b in widget._position_checkboxes if b.isChecked()]
    assert ticked == position_names[:1], f"a drop ticks the first position, not {ticked}"
    assert Path(widget._file_edit.text()).samefile(nd2_path), widget._file_edit.text()

    facts["dropped_channels"] = loaded_labels
    facts["skipped_channels"] = skipped_labels
    facts["render_top_after_drop"] = viewer.layers[-1].name
    facts["contrast_limits_after_drop"] = {
        layer.name: [round(float(v), 2) for v in layer.contrast_limits] for layer in viewer.layers
    }
    facts["contrast_limits_range_after_drop"] = {
        layer.name: [round(float(v), 2) for v in layer.contrast_limits_range] for layer in viewer.layers
    }
    for layer in viewer.layers:
        assert tuple(float(v) for v in layer.contrast_limits_range) == (0.0, 65535.0), (
            f"expected full uint16 contrast_limits_range on {layer.name}, got {layer.contrast_limits_range}"
        )
        assert float(layer.contrast_limits[1]) < 10000.0, (
            f"expected sampled contrast limits on {layer.name}, got {layer.contrast_limits}"
        )
    QApplication.processEvents()
    facts["canvas_lit_fraction"]["beat1_drop"] = _assert_canvas_nonempty(viewer, "beat 1 (drop)")
    print(f"  beat 1 dropped: {dropped}, skipped: {skipped_labels}")
    rec.hold(10)
    beat1_frame = len(rec.frames) - 1
    rec.mark("beat1_drop")

    # -- Beat 2: Short hold on the two-colour composite in wavelength colours. -
    rec.mark("beat2_composite")
    facts["beat2_colours_880px"] = _assert_dual_colour_visible(viewer, "beat 2 (composite)")
    rec.hold(24)
    beat2_frame = len(rec.frames) - 1
    facts["canvas_lit_fraction"]["beat2_composite"] = _assert_canvas_nonempty(viewer, "beat 2 (composite)")

    # Dismiss any visible drop notification toast via its real close button so
    # the scale bar stays completely unobstructed in Beats 3 and 4.
    for w_item in list(QApplication.allWidgets()):
        if type(w_item).__name__ == "NapariQtNotification" and w_item.isVisible():
            close_btn = getattr(w_item, "close_button", None)
            if close_btn is not None and close_btn.isVisible():
                rec.click_widget(close_btn, settle=3)
                break

    # -- Beat 3: Tick a second position and press Update -> automatic gallery. -
    summary_before = widget._summary_label.text()
    verdict_before = widget._strategy_label.text()
    rec.scroll_into_view(scroll_area, widget._position_checkboxes[1], notch=120)
    rec.click_widget(widget._position_checkboxes[1], settle=10, at_indicator=True)
    assert widget._summary_label.text() != summary_before, "ticking a position must change the summary"
    facts["verdict_changed_on_position"] = widget._strategy_label.text() != verdict_before
    wanted = [b.text() for b in widget._channel_checkboxes if b.isChecked()]
    difference = widget._update_preview_label.text()
    facts["difference_line"] = difference
    assert f"{len(wanted)} to add" in difference, difference
    assert "to remove" not in difference, f"the drop should have left nothing to remove: {difference}"
    print(f"  beat 3 preview: {difference!r}")

    # Capture the clean panel screenshot (no cursor overlay) with Position 1 ticked.
    panel_png = out_dir / "screenshot-panel.png"
    inner = scroll_area.widget()
    inner.resize(inner.width(), max(inner.sizeHint().height(), inner.height()))
    QApplication.processEvents()
    _write_png(_qimage_to_array(inner.grab().toImage()), panel_png)
    facts["panel_png_frame"] = len(rec.frames) - 1

    update = one_button(widget, "Update")
    rec.scroll_into_view(scroll_area, update, notch=120)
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
            and bool(_viewer_grid(viewer).enabled)
        )

    rec.click_widget(one_button(widget, "Update"), settle=4)
    settle_until(settled, what=f"{expected} layers in automatic gallery")
    names = [layer.name for layer in viewer.layers]
    assert all(layer in viewer.layers for layer in kept), "a kept layer was rebuilt rather than left alone"
    QApplication.processEvents()
    grid = _viewer_grid(viewer)
    assert int(grid.stride) == -len(wanted), f"expected gallery stride {-len(wanted)}, got {grid.stride}"
    assert tuple(int(v) for v in grid.shape) == (-1, -1), f"expected auto gallery shape (-1, -1), got {grid.shape}"
    # Verify shared per-channel contrast limits across pos0 and pos1 and full dtype slider range.
    by_ch: dict[int, list[tuple[float, float]]] = {}
    for layer in viewer.layers:
        rec_meta = (layer.metadata or {}).get("napari_nd2_loader") or {}
        ch_idx = int(rec_meta["channel_index"])
        by_ch.setdefault(ch_idx, []).append(tuple(float(v) for v in layer.contrast_limits))
        assert tuple(float(v) for v in layer.contrast_limits_range) == (0.0, 65535.0), (
            f"expected full uint16 range on {layer.name}, got {layer.contrast_limits_range}"
        )
    for ch_idx, lims in by_ch.items():
        assert len(lims) == 2 and lims[0] == lims[1], (
            f"channel {ch_idx} positions must share contrast_limits, got {lims}"
        )
    facts["contrast_limits_after_gallery"] = {
        layer.name: [round(float(v), 2) for v in layer.contrast_limits] for layer in viewer.layers
    }
    facts["gallery_stride"] = int(grid.stride)
    facts["canvas_lit_fraction"]["beat3_gallery"] = _assert_canvas_nonempty(viewer, "beat 3 (gallery)")
    facts["tile_edge_clip_beat3"] = _assert_gallery_uncropped(viewer, "beat 3 (gallery)")
    print(f"  beat 3 gallery: {names}, grid={grid.enabled}, stride={grid.stride}")
    rec.mark("beat3_gallery")
    rec.hold(26)
    beat3_frame = len(rec.frames) - 1

    # -- Beat 4: Units -> Calibrated (µm), then Update -> 0 opens, same data,
    # rescaled in place, camera refitted, scale bar switches to µm. -----------
    scales_before = [tuple(float(v) for v in layer.scale) for layer in viewer.layers]
    data_ids_before = [id(layer.data) for layer in viewer.layers]
    file_opens = 0
    real_nd2_open = nd2.ND2File.__init__

    def _counting_open(self, *args, **kwargs):
        nonlocal file_opens
        file_opens += 1
        return real_nd2_open(self, *args, **kwargs)

    um_radio = widget._units_physical_radio
    rec.scroll_into_view(scroll_area, um_radio, notch=120)
    rec.click_widget(um_radio, settle=10, at_indicator=True)
    update = one_button(widget, "Update")
    rec.scroll_into_view(scroll_area, widget._update_preview_label, notch=120)
    rec.scroll_into_view(scroll_area, update, notch=120)

    nd2.ND2File.__init__ = _counting_open
    try:
        rec.click_widget(update, settle=4)
        settle_until(
            lambda: all(tuple(float(v) for v in layer.scale) != (1.0,) * layer.ndim for layer in viewer.layers),
            what="every layer to rescale to Calibrated (µm)",
        )
    finally:
        nd2.ND2File.__init__ = real_nd2_open

    assert file_opens == 0, f"Units rescale via Update opened the ND2 file {file_opens} time(s)"
    assert [id(layer.data) for layer in viewer.layers] == data_ids_before, "Units rescale replaced layer data"
    scales_after = [tuple(float(v) for v in layer.scale) for layer in viewer.layers]
    assert len(set(scales_after)) == 1, f"the group must move together, got {scales_after}"
    z_stretch = scales_after[0][0] / scales_after[0][-1]
    facts["rescale_file_opens"] = file_opens
    facts["scale_um"] = list(scales_after[0])
    facts["z_stretch"] = round(z_stretch, 3)
    facts["scales_before"] = [list(s) for s in scales_before][:1]
    facts["canvas_lit_fraction"]["beat4_microns"] = _assert_canvas_nonempty(viewer, "beat 4 (calibrated µm)")
    facts["tile_edge_clip_beat4"] = _assert_gallery_uncropped(viewer, "beat 4 (calibrated µm)")
    print(f"  beat 4 µm: scale {scales_after[0]} (Z is {z_stretch:.2f}x XY), opens={file_opens}")
    rec.mark("beat4_microns")
    rec.hold(26)
    beat4_frame = len(rec.frames) - 1

    # -- Beat 5: Switch to 3D, wheel-zoom out visibly, then tilt to show true Z proportions.
    beat5_6_edge_checks: list[dict] = []

    def _record_edge(label: str) -> None:
        fracs, outer = _tile_edge_metrics(viewer, border_px=8, outer_px=2)
        beat5_6_edge_checks.append(
            {"label": label, "frame": len(rec.frames) - 1, "edge_lit": fracs, "outer_2px": outer}
        )

    rec.click_widget(_viewer_buttons(viewer).ndisplayButton, settle=0)
    settle_until(lambda: viewer.dims.ndisplay == 3, what="3D display")
    for s_i in range(6):
        rec._grab()
        _record_edge(f"beat5_3d_settle_{s_i:02d}")
    facts["canvas_lit_fraction"]["beat5_3d_flat"] = _assert_canvas_nonempty(viewer, "beat 5 (3D initial)")
    canvas_widget = viewer.window._qt_viewer.canvas.native
    facts["beat5_wheel_zoom"] = rec.wheel_zoom_canvas(canvas_widget, steps=9, notch=-60, on_frame=_record_edge)
    rec.drag_canvas(canvas_widget, frames=20, on_frame=_record_edge)
    facts["canvas_lit_fraction"]["beat5_3d_tilted"] = _assert_canvas_nonempty(viewer, "beat 5 (3D tilted)")
    facts["tile_edge_clip_beat5"] = _assert_gallery_uncropped(
        viewer, "beat 5 (3D tilted)", max_edge_lit=0.005, max_outer_px=0
    )
    rec.mark("beat5_3d")
    for hold_i in range(6):
        rec._grab()
        _record_edge(f"beat5_hold_{hold_i:02d}")
    beat5_frame = len(rec.frames) - 1

    # Capture the clean loaded screenshot (full window, no cursor overlay).
    loaded_png = out_dir / "screenshot-loaded.png"
    _write_png(np.asarray(viewer.window.screenshot(canvas_only=False, flash=False))[..., :3], loaded_png)
    facts["loaded_png_frame"] = len(rec.frames) - 1
    facts["state_line"] = widget._layer_state_label.text()
    facts["layer_names"] = names

    # -- Beat 6: Final frame hold (~1.8 s). -----------------------------------
    rec.mark("beat6_hold")
    for hold_i in range(18):
        rec._grab()
        _record_edge(f"beat6_hold_{hold_i:02d}")
    beat6_frame = len(rec.frames) - 1
    facts["tile_edge_clip_beat6"] = _assert_gallery_uncropped(
        viewer, "beat 6 (final hold)", max_edge_lit=0.005, max_outer_px=0
    )
    worst_3d_frame = max(beat5_6_edge_checks, key=lambda item: (max(item["outer_2px"]), max(item["edge_lit"])))
    facts["beat5_6_frames_checked"] = len(beat5_6_edge_checks)
    facts["beat5_6_worst_edge_frame"] = worst_3d_frame
    cropped_3d = [item for item in beat5_6_edge_checks if max(item["edge_lit"]) > 0.005 or max(item["outer_2px"]) > 0]
    if cropped_3d:
        raise AssertionError(f"beat 5/6: {len(cropped_3d)} 3D frame(s) cropped at tile edge; worst={worst_3d_frame}")

    size_mb = rec.write_gif(gif_path)
    facts["frames"] = len(rec.frames)
    facts["fps"] = FPS
    facts["duration_s"] = round(len(rec.frames) / FPS, 2)
    facts["gif_mb"] = round(size_mb, 3)
    facts["beats"] = rec.beats
    if mp4_path is not None:
        facts["mp4_mb"] = round(rec.write_mp4(mp4_path), 3)
    if contact_sheet_path is not None:
        # Show Beat 1 mid-drag right before drop so Tile 1 depicts the drag-and-drop
        # while Tile 2 depicts the landed two-colour composite and filled panel.
        beat1_drag_frame = max(0, rec.beats.get("drop", beat1_frame) - 3)
        rec.write_contact_sheet(
            contact_sheet_path,
            [
                ("1. Drag & drop .nd2 onto canvas", beat1_drag_frame),
                ("2. Composite in wavelength colours", beat2_frame),
                ("3. Pos 1 + Update -> gallery", beat3_frame),
                ("4. Calibrated (µm) + Update", beat4_frame),
                ("5. 3D true Z proportions", beat5_frame),
                ("6. Final hold", beat6_frame),
            ],
        )
    viewer.close()
    return facts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, help="record your own ND2 instead of the public sample")
    parser.add_argument("-o", "--output", type=Path, default=REPO / "docs" / "demo.gif")
    parser.add_argument("--mp4", type=Path, help="also encode an H.264 MP4 of the same take for talks")
    parser.add_argument("--contact-sheet", type=Path, help="also write a 6-beat contact sheet PNG")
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
    facts = produce(
        nd2_file,
        out_dir,
        args.output,
        mp4_path=args.mp4,
        contact_sheet_path=args.contact_sheet,
    )
    text = json.dumps(facts, indent=2, default=str)
    print("\n" + text)
    if args.facts:
        args.facts.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
