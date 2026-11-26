"""Real Qt QDropEvent acceptance tests: drops an ND2 onto QtViewer with heartbeat & guards.

Skipped when ``QT_QPA_PLATFORM=offscreen`` because constructing a real GL
``napari.Viewer`` segfaults on macOS offscreen; runs in CI on Linux under
``xvfb-run`` and locally with ``env -u QT_QPA_PLATFORM``.

Each test runs the real viewer in a fresh subprocess with ``NAPARI_CONFIG`` set
before ``napari`` is imported, so it can never touch the user's real napari
settings file or collide with ``pytest-qt``'s in-process ``QApplication``.
"""

from __future__ import annotations

import os
import sys
import json
import subprocess
from pathlib import Path

import pytest

_DATA_DIR = Path(__file__).resolve().parent.parent / ".data" / "napari-nd2-loader"
SAMPLE = _DATA_DIR / "header_test1.nd2"
MULTIPOS_SAMPLE = _DATA_DIR / "StainingA_SphereCtrl_006.nd2"

needs_real_display = pytest.mark.skipif(
    os.environ.get("QT_QPA_PLATFORM", "").lower() in {"offscreen", "minimal"},
    reason="requires a real or Xvfb display (unset QT_QPA_PLATFORM or run under xvfb-run)",
)
needs_sample = pytest.mark.skipif(
    not SAMPLE.exists(),
    reason="run scripts/download_samples.py for the real ND2 sample",
)
needs_multipos = pytest.mark.skipif(
    not MULTIPOS_SAMPLE.exists(),
    reason="optional local multi-position ND2 sample not present",
)

_CHILD_SCRIPT = r"""
import json
import sys
import time

import napari
import nd2
from qtpy.QtCore import QMimeData, QPoint, QPointF, Qt, QTimer, QUrl
from qtpy.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from qtpy.QtWidgets import QApplication

import napari_nd2_loader._bridge as bridge
import napari_nd2_loader._display as display
import napari_nd2_loader._reader as reader

sample_path = sys.argv[1]

viewer = napari.Viewer(show=True)
window = viewer.window._qt_window
window.resize(1200, 800)

hb = {"last": time.monotonic(), "max_gap_ms": 0.0}


def on_hb():
    now = time.monotonic()
    gap = (now - hb["last"]) * 1000.0
    hb["last"] = now
    if gap > hb["max_gap_ms"]:
        hb["max_gap_ms"] = gap


timer = QTimer()
timer.setInterval(100)
timer.timeout.connect(on_hb)
timer.start()

calls = {"reader": 0, "dock_show": 0, "read_frame": 0, "asarray": 0}
orig_read = reader.reader_function
orig_show = bridge.show_prefilled
orig_read_frame = nd2.ND2File.read_frame
orig_asarray = nd2.ND2File.asarray


def spy_read(p):
    calls["reader"] += 1
    return orig_read(p)


def spy_show(v, snap):
    calls["dock_show"] += 1
    return orig_show(v, snap)


def spy_read_frame(self, *args, **kwargs):
    calls["read_frame"] += 1
    return orig_read_frame(self, *args, **kwargs)


def spy_asarray(self, *args, **kwargs):
    calls["asarray"] += 1
    return orig_asarray(self, *args, **kwargs)


reader.reader_function = spy_read
bridge.show_prefilled = spy_show
nd2.ND2File.read_frame = spy_read_frame
nd2.ND2File.asarray = spy_asarray

try:
    for _ in range(10):
        QApplication.processEvents()
        time.sleep(0.02)

    hb["last"] = time.monotonic()
    hb["max_gap_ms"] = 0.0

    qt_viewer = viewer.window._qt_viewer
    canvas_w = qt_viewer.canvas.native
    center = canvas_w.mapTo(window, QPoint(canvas_w.width() // 2, canvas_w.height() // 2))
    target = window.childAt(center)
    while target is not None and not target.acceptDrops():
        target = target.parentWidget()
    if target is None:
        target = qt_viewer
    local = target.mapFrom(window, center)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(sample_path)])
    action = Qt.DropAction.CopyAction
    btn = Qt.MouseButton.LeftButton
    mod = Qt.KeyboardModifier.NoModifier

    QApplication.sendEvent(target, QDragEnterEvent(local, action, mime, btn, mod))
    QApplication.sendEvent(target, QDragMoveEvent(local, action, mime, btn, mod))
    QApplication.sendEvent(target, QDropEvent(QPointF(local), action, mime, btn, mod))

    for _ in range(15):
        QApplication.processEvents()
        time.sleep(0.02)

    read_frame_after_drop = calls["read_frame"]
    display_calls = [0]
    orig_refresh = display.refresh

    def spy_refresh(v):
        display_calls[0] += 1
        return orig_refresh(v)

    display.refresh = spy_refresh
    cur = list(viewer.dims.current_step)
    for idx in range(min(4, int(viewer.dims.nsteps[0]))):
        cur[0] = idx
        viewer.dims.current_step = tuple(cur)
        QApplication.processEvents()

    result = {
        "calls": calls,
        "read_frame_after_drop": read_frame_after_drop,
        "read_frame_after_sliders": calls["read_frame"],
        "layer_names": [layer.name for layer in viewer.layers],
        "blendings": [str(layer.blending) for layer in viewer.layers],
        "contrast_limits": [[float(v) for v in layer.contrast_limits] for layer in viewer.layers],
        "loop_guard_tripped": bool(display.loop_guard_tripped(viewer)),
        "max_gap_ms": round(hb["max_gap_ms"], 1),
        "slider_display_calls": display_calls[0],
    }
    print("REAL_DROP_JSON:" + json.dumps(result))
finally:
    timer.stop()
    viewer.close()
    QApplication.processEvents()
"""


_STANDIN_MULTIPOS_SCRIPT = r"""
import json
import sys
import time
from types import SimpleNamespace

import dask.array as da
import napari
import nd2
import numpy as np
from qtpy.QtCore import QMimeData, QPoint, QPointF, Qt, QTimer, QUrl
from qtpy.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from qtpy.QtWidgets import QApplication

import napari_nd2_loader._bridge as bridge
import napari_nd2_loader._display as display
import napari_nd2_loader._reader as reader

dummy_path = sys.argv[1]

# Counting multi-position ND2File stand-in at the nd2.ND2File reader boundary:
# P=4, Z=6, C=4 (2 blank + 2 fluorescent), Y=32, X=32 -> small enough to run
# eagerly under Auto, so an eager whole-file regression would compute P=1..3
# blocks or call asarray().
truth = np.arange(4 * 6 * 4 * 32 * 32, dtype=np.uint16).reshape(4, 6, 4, 32, 32)
counts = {"asarray": 0, "p0_blocks": 0, "non_p0_blocks": 0, "blocks": []}


def read_block(block_id=None):
    bid = tuple(int(v) for v in block_id)
    counts["blocks"].append(bid)
    p, z = bid[0], bid[1]
    if p == 0:
        counts["p0_blocks"] += 1
    else:
        counts["non_p0_blocks"] += 1
    return truth[p : p + 1, z : z + 1, :, :, :]


class CountingMultiPosND2:
    sizes = {"P": 4, "Z": 6, "C": 4, "Y": 32, "X": 32}
    is_rgb = False
    is_legacy = False
    attributes = SimpleNamespace(bitsPerComponentInMemory=16, pixelDataType="unsigned")
    metadata = SimpleNamespace(
        channels=[
            SimpleNamespace(
                channel=SimpleNamespace(name=name, emissionLambdaNm=em, colorRGB=rgb),
                volume=SimpleNamespace(axesCalibration=(0.5, 0.5, 2.0)),
            )
            for name, em, rgb in (
                ("Blank", None, None),
                ("mCherry", 610.0, None),
                ("Black", None, None),
                ("Cy5", 670.0, None),
            )
        ]
    )

    def __init__(self, path, *args, **kwargs):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def voxel_size(self):
        return SimpleNamespace(x=0.5, y=0.5, z=2.0)

    def to_dask(self, **kwargs):
        return da.map_blocks(
            read_block,
            chunks=((1,) * 4, (1,) * 6, (4,), (32,), (32,)),
            dtype=np.uint16,
        )

    def asarray(self):
        counts["asarray"] += 1
        return truth.copy()


nd2.ND2File = CountingMultiPosND2

viewer = napari.Viewer(show=True)
window = viewer.window._qt_window
window.resize(1200, 800)

hb = {"last": time.monotonic(), "max_gap_ms": 0.0}


def on_hb():
    now = time.monotonic()
    gap = (now - hb["last"]) * 1000.0
    hb["last"] = now
    if gap > hb["max_gap_ms"]:
        hb["max_gap_ms"] = gap


timer = QTimer()
timer.setInterval(100)
timer.timeout.connect(on_hb)
timer.start()

calls = {"reader": 0, "dock_show": 0}
orig_read = reader.reader_function
orig_show = bridge.show_prefilled


def spy_read(p):
    calls["reader"] += 1
    return orig_read(p)


def spy_show(v, snap):
    calls["dock_show"] += 1
    return orig_show(v, snap)


reader.reader_function = spy_read
bridge.show_prefilled = spy_show

try:
    for _ in range(10):
        QApplication.processEvents()
        time.sleep(0.02)

    hb["last"] = time.monotonic()
    hb["max_gap_ms"] = 0.0

    qt_viewer = viewer.window._qt_viewer
    canvas_w = qt_viewer.canvas.native
    center = canvas_w.mapTo(window, QPoint(canvas_w.width() // 2, canvas_w.height() // 2))
    target = window.childAt(center)
    while target is not None and not target.acceptDrops():
        target = target.parentWidget()
    if target is None:
        target = qt_viewer
    local = target.mapFrom(window, center)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(dummy_path)])
    action = Qt.DropAction.CopyAction
    btn = Qt.MouseButton.LeftButton
    mod = Qt.KeyboardModifier.NoModifier

    QApplication.sendEvent(target, QDragEnterEvent(local, action, mime, btn, mod))
    QApplication.sendEvent(target, QDragMoveEvent(local, action, mime, btn, mod))
    QApplication.sendEvent(target, QDropEvent(QPointF(local), action, mime, btn, mod))

    for _ in range(15):
        QApplication.processEvents()
        time.sleep(0.02)

    display_calls = [0]
    orig_refresh = display.refresh

    def spy_refresh(v):
        display_calls[0] += 1
        return orig_refresh(v)

    display.refresh = spy_refresh
    cur = list(viewer.dims.current_step)
    for idx in range(min(4, int(viewer.dims.nsteps[0]))):
        cur[0] = idx
        viewer.dims.current_step = tuple(cur)
        QApplication.processEvents()

    result = {
        "calls": calls,
        "counts": counts,
        "layer_names": [layer.name for layer in viewer.layers],
        "layer_types": [type(layer.data).__name__ for layer in viewer.layers],
        "blendings": [str(layer.blending) for layer in viewer.layers],
        "loop_guard_tripped": bool(display.loop_guard_tripped(viewer)),
        "max_gap_ms": round(hb["max_gap_ms"], 1),
        "slider_display_calls": display_calls[0],
    }
    print("REAL_DROP_JSON:" + json.dumps(result))
finally:
    timer.stop()
    viewer.close()
    QApplication.processEvents()
"""


def _run_real_drop(sample: Path, tmp_path: Path, script: str = _CHILD_SCRIPT) -> dict:
    env = os.environ.copy()
    env["NAPARI_CONFIG"] = str(tmp_path / "settings.yaml")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(sample)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"drop subprocess failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    for line in proc.stdout.splitlines():
        if line.startswith("REAL_DROP_JSON:"):
            return json.loads(line.split("REAL_DROP_JSON:", 1)[1])
    raise AssertionError(f"missing REAL_DROP_JSON marker:\n{proc.stdout}\n{proc.stderr}")


@needs_real_display
@needs_sample
def test_real_qt_drop_loads_without_hang_or_slider_display_calls(tmp_path: Path) -> None:
    """Deliver QDragEnterEvent -> QDragMoveEvent -> QDropEvent to napari's drop target."""
    res = _run_real_drop(SAMPLE, tmp_path)
    assert res["calls"]["reader"] == 1
    assert res["calls"]["dock_show"] == 1
    assert res["calls"]["asarray"] == 0
    # header_test1.nd2 (T=7, Z=3) opens lazily under Auto: drop reads at most
    # 3 shared sampled frames for initial contrast plus napari's initial slice(s).
    assert res["read_frame_after_drop"] <= 5
    assert res["read_frame_after_sliders"] < 21
    assert len(res["layer_names"]) == 2
    assert res["blendings"] == ["translucent_no_depth", "additive"]
    assert all(lo < hi for lo, hi in res["contrast_limits"])
    assert res["loop_guard_tripped"] is False
    # A real hang lasts many seconds; shared CI runners alone reach ~2.2 s here.
    assert res["max_gap_ms"] < 5000.0, f"drop stalled event loop for {res['max_gap_ms']} ms"
    assert res["slider_display_calls"] == 0


@needs_real_display
def test_real_qt_drop_eager_multiposition_standin_reads_only_first_position(tmp_path: Path) -> None:
    """CI-always real-display drop guard with a counting multi-position stand-in at the nd2 boundary.

    Runs unconditionally on any real/Xvfb display without extra downloads so an
    eager whole-file drop regression (calling asarray() or computing P>0 blocks)
    fails CI directly.
    """
    dummy = tmp_path / "synthetic_multipos.nd2"
    dummy.write_bytes(b"ND2-STANDIN")
    res = _run_real_drop(dummy, tmp_path, script=_STANDIN_MULTIPOS_SCRIPT)
    assert res["calls"]["reader"] == 1
    assert res["calls"]["dock_show"] == 1
    assert res["counts"]["asarray"] == 0, "eager multi-position drop must never call asarray()"
    assert res["counts"]["non_p0_blocks"] == 0, f"read blocks beyond P=0: {res['counts']}"
    assert res["counts"]["p0_blocks"] == 6, f"expected 6 P=0 Z-blocks once each, got {res['counts']}"
    assert res["layer_names"] == ["synthetic_multipos_Cy5", "synthetic_multipos_mCherry"]
    assert res["layer_types"] == ["ndarray", "ndarray"], "small multi-pos drop should be eager numpy arrays"
    assert res["blendings"] == ["translucent_no_depth", "additive"]
    assert res["loop_guard_tripped"] is False
    # A real hang lasts many seconds; shared CI runners alone reach ~2.2 s here.
    assert res["max_gap_ms"] < 5000.0, f"drop stalled event loop for {res['max_gap_ms']} ms"
    assert res["slider_display_calls"] == 0


@needs_real_display
@needs_multipos
def test_real_qt_drop_multiposition_reads_only_first_position(tmp_path: Path) -> None:
    """Dropping a 4-position ND2 reads only position 0 (27 frames, never all 108)."""
    res = _run_real_drop(MULTIPOS_SAMPLE, tmp_path)
    assert res["calls"]["reader"] == 1
    assert res["calls"]["dock_show"] == 1
    assert res["calls"]["asarray"] == 0
    assert res["read_frame_after_drop"] == 27
    assert res["read_frame_after_sliders"] == 27
    assert len(res["layer_names"]) == 2
    assert res["blendings"] == ["translucent_no_depth", "additive"]
    assert res["loop_guard_tripped"] is False
    assert res["max_gap_ms"] < 4000.0, f"drop stalled event loop for {res['max_gap_ms']} ms"
    assert res["slider_display_calls"] == 0
