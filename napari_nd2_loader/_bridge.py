"""Open the dock widget after a drop, prefilled, and never anywhere else.

The guarantee, stated this narrowly and no wider: any compatible read executing
on the Qt GUI main thread for the captured active viewer may show or focus the
widget, prefilled, exactly once after the load succeeds. A headless read, an
off-thread read, and a read that cannot be assigned to one viewer stay
data-only.

A programmatic ``viewer.open(path, plugin=None)`` on the main thread is
indistinguishable from a drag and drop at the reader boundary. There is no
call-stack inspection here and no caller detection, because both would be
guessing about which of two identical situations this is, and a wrong guess
opens someone's dock widget in the middle of a script.

Ownership is decided in ``_registry`` by object identity, never by metadata.
This module contributes nothing to that decision. It decides only *when Qt may
be touched*, which is the one question that needs Qt to answer.

Everything Qt is here, and nothing else is. The reader imports this only when
napari and a Qt binding are already loaded.
"""

from __future__ import annotations

import weakref
import contextlib
from typing import Any
from dataclasses import field, dataclass

from qtpy.QtCore import QTimer, QThread
from qtpy.QtWidgets import QApplication

from ._core import _suppressed
from ._registry import tickets

#: How long a ticket may stay open before it is abandoned. Long enough for napari
#: to finish inserting a large batch, short enough that a load which failed
#: part-way does not hold its arrays alive for the session. Nothing is shown when
#: this fires: a ticket that never sealed describes a load that never landed.
_TICKET_TIMEOUT_MS = 30_000

#: The plugin name npe2 knows this by. Used only to ask napari for our own dock
#: widget, never to look one up by title.
_PLUGIN = "napari-nd2-loader"


@dataclass
class _ViewerState:
    """What the bridge is doing for one viewer."""

    #: The connected callback. napari 0.7.0's emitter holds it strongly, so this
    #: is not what keeps it alive. It is kept so it can be disconnected again,
    #: which is the only way to stop watching a viewer.
    observer: Any = None
    #: True between a seal and the deferred open that answers it.
    open_scheduled: bool = False
    #: The snapshot to prefill from, from the last ticket that sealed.
    pending: dict[str, Any] = field(default_factory=dict)
    #: Seal order of that ticket, so "last" means last to complete rather than
    #: last to be asked for. Two files dropped together are read in one order and
    #: finish in another.
    pending_order: int = -1


#: Per viewer, dying with it. Nothing here keeps a viewer alive.
_states: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def on_gui_thread() -> bool:
    """Whether this call is on the thread the Qt GUI lives on.

    A Qt call from a worker thread raises nothing, prints nothing and appears to
    work, and destroying a widget from one hangs the process with no output at
    all. Qt does not say, so this asks.
    """
    app = QApplication.instance()
    return app is not None and QThread.currentThread() is app.thread()


def _current_viewer():
    """Napari's own answer, or None. Imported late, so a headless import is clean."""
    try:
        from napari import current_viewer

        return current_viewer()
    except Exception as exc:
        _suppressed("ask napari which viewer is current", exc, expected=True)
        return None


def _gui_ready(viewer=None) -> tuple[bool, str]:
    """All four guards, together, and which one refused.

    Together and not in sequence: each is necessary and none is sufficient. A
    QApplication can exist with no window, a viewer can exist with no window
    while it is being torn down, and the whole check can be run from a worker
    thread where every individual answer is true and acting on them is not safe.
    """
    if QApplication.instance() is None:
        return False, "there is no QApplication"
    if not on_gui_thread():
        return False, "this is not the Qt GUI thread"
    if _current_viewer() is None:
        return False, "napari reports no current viewer"
    if viewer is not None and getattr(viewer, "window", None) is None:
        return False, "the captured viewer has no window"
    return True, ""


def capture_viewer():
    """The viewer a drop is landing in, or None when this is not that situation.

    Called from the reader's probe, so it must be cheap and must never raise.
    Returning None is the ordinary answer everywhere except a real GUI, and it
    means the read goes ahead as data only.
    """
    ready, _why = _gui_ready()
    if not ready:
        return None
    viewer = _current_viewer()
    if getattr(viewer, "window", None) is None:
        return None
    _watch(viewer)
    return viewer


def _watch(viewer) -> None:
    """Listen for inserts on this viewer, once.

    Idempotent, because the probe runs again for every file dropped and a second
    connection would claim every layer twice.
    """
    if viewer in _states:
        return
    state = _ViewerState()
    _states[viewer] = state

    ref = weakref.ref(viewer)

    def observe(event) -> None:
        # Read the event inside the callback. napari pops the event's source
        # stack when emission ends, so an event stored and inspected afterwards
        # reports source None.
        target = ref()
        if target is None:
            return
        try:
            sealed = tickets.offer(target, getattr(event, "value", None))
        except Exception as exc:
            # An observer that raises unwinds through napari's own insert loop,
            # which would turn a cosmetic convenience into a failed load.
            _suppressed("claim an inserted layer for this plugin", exc)
            return
        if sealed is not None:
            _remember(target, sealed)
            _schedule_open(target)

    state.observer = observe
    try:
        viewer.layers.events.inserted.connect(observe)
    except (AttributeError, TypeError) as exc:
        _states.pop(viewer, None)
        _suppressed("watch the viewer's layer list for our own layers", exc)


def _remember(viewer, ticket) -> None:
    """Keep the snapshot of whichever ticket sealed last.

    Last means last to seal, not last to be asked for. Two files dropped without
    Shift are two reader calls and two tickets, and which finishes first is
    napari's business. Both groups are kept and every layer of both is registered.
    This decides only which one the panel is prefilled from.
    """
    state = _states.get(viewer)
    if state is None:
        return
    order = ticket.seal_order or 0
    if order >= state.pending_order:
        state.pending_order = order
        state.pending = dict(ticket.snapshot)


def _schedule_open(viewer) -> None:
    """Ask to show the dock once, after this batch of inserts has finished.

    Deferred, because there is no batch signal to wait for: napari emits
    ``inserted`` per layer and nothing marks the end of one reader's batch, and
    on napari 0.7.0 ``begin_batch`` and ``end_batch`` fire on removal only. So
    the end of the batch is the end of the event-loop turn, which in Qt is a
    zero-delay singleShot.

    The once-flag is what makes two files dropped together open the dock once.
    """
    state = _states.get(viewer)
    if state is None or state.open_scheduled:
        return
    state.open_scheduled = True
    ref = weakref.ref(viewer)
    QTimer.singleShot(0, lambda: _open_now(ref))


def _open_now(ref) -> None:
    """Show the dock and prefill it, if every guard still holds.

    Re-checked here rather than trusted from the moment the timer was set. A lot
    can happen in one turn of the event loop, including the viewer being closed,
    and the guards are cheap.
    """
    viewer = ref()
    if viewer is None:
        return
    state = _states.get(viewer)
    if state is None:
        return
    state.open_scheduled = False
    snapshot, state.pending = state.pending, {}
    state.pending_order = -1
    if not snapshot:
        return

    ready, why = _gui_ready(viewer)
    if not ready:
        _suppressed(f"show the ND2 Loader ({why})", RuntimeError(why), expected=True)
        return

    try:
        show_prefilled(viewer, snapshot)
    except Exception as exc:
        # The pixels are already in the viewer and are not affected by this. A
        # dock that did not open is a convenience that did not happen.
        _suppressed("show the ND2 Loader after a load", exc)


def show_prefilled(viewer, snapshot: dict[str, Any]) -> None:
    """Show this plugin's dock widget and fill it in from ``snapshot``.

    Exactly what ``add_plugin_dock_widget`` returns is used: the dock wrapper and
    the inner widget, in that order. No title lookup, no scan of ``dock_widgets``
    and no duck-typing on a method name, all of which can land on another
    plugin's dock.

    napari returns an already-docked widget as it is and does not show it, so a
    dock the user had hidden stays hidden unless this shows it. That is why the
    two calls below are here rather than left to napari.
    """
    dock, inner = viewer.window.add_plugin_dock_widget(_PLUGIN)
    dock.show()
    dock.raise_()
    inner.prefill(snapshot)


def arm_timeout(viewer, load_ids: list[str]) -> None:
    """Abandon THESE loads on this viewer, if they have not sealed by the timeout.

    A ticket holds its arrays alive until it seals, so a load that fails between
    the reader returning and napari inserting must not leave one open for the
    session.

    By name, and not "everything still open on this viewer". Two files dropped
    seconds apart arm two timers, and a blanket abandon from the first would
    disown the second while it is still legitimately pending: no registry group,
    no prefill, and a panel that cannot see its own layers.
    """
    ref = weakref.ref(viewer)
    armed = list(load_ids)

    def give_up() -> None:
        target = ref()
        if target is None:
            return
        dropped = sum(tickets.abandon(target, load_id) for load_id in armed)
        if dropped:
            _suppressed(
                f"claim {dropped} load(s) that napari never inserted",
                TimeoutError("no layers arrived"),
                expected=True,
            )
            # The read paused the gallery for a batch that never landed.
            with contextlib.suppress(Exception):
                from ._display import refresh

                refresh(target)

    QTimer.singleShot(_TICKET_TIMEOUT_MS, give_up)


def reset_for_testing() -> None:
    """Stop watching every viewer, and disconnect from each one.

    Both halves are needed. napari 0.7.0's emitter holds the callback strongly,
    so clearing the map alone leaves the observer connected and firing, while the
    ``viewer in _states`` guard that makes watching idempotent is gone: watching
    that viewer again double-connects it, and one insert then consumes two slots
    of one ticket.
    """
    for viewer, state in list(_states.items()):
        if state.observer is not None:
            with contextlib.suppress(Exception):
                viewer.layers.events.inserted.disconnect(state.observer)
    _states.clear()
