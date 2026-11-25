"""Per-viewer plugin settings, held in memory for the process lifetime.

Settings belong to a viewer rather than to the process, because two viewers in
one session are ordinary use and a choice made in one window must not reach
through to another.

Nothing here is written to disk. These are session preferences about how layers
are *displayed*. The physical voxel size itself always lives on the layer, in
``metadata['physical_scale']``, and is never derived from this module.
"""

from __future__ import annotations

import weakref
from typing import Any
from dataclasses import dataclass


@dataclass
class ND2Settings:
    """Session defaults for ND2 files opened in one viewer.

    Attributes:
        use_physical_scale: Default Units radio state when a fresh panel opens
            or a new file is browsed in this viewer. Off by default (Pixels),
            so masks drawn at scale 1 overlay the image pixel for pixel.
            Changing this setting seeds newly opened rows only; it does not
            alter existing rows, already-loaded layers, or drag-and-drop loads
            (which always load in pixels). The physical voxel size is kept on
            every layer's metadata either way.
    """

    use_physical_scale: bool = False


# Settings for viewers that have not diverged yet, and the answer for callers
# with no viewer at all (a script, or a headless open).
_default = ND2Settings()

# Keyed weakly, so closing a viewer releases its settings and this never keeps a
# viewer alive.
_per_viewer: weakref.WeakKeyDictionary[Any, ND2Settings] = weakref.WeakKeyDictionary()


def get_settings(viewer: Any | None = None) -> ND2Settings:
    """Return the settings for ``viewer``, or the process default without one.

    A viewer seen for the first time inherits the current default and then keeps
    its own copy, so changing one viewer never reaches another.

    Falls back to the default for a viewer that cannot key a weak mapping.
    napari's ``ViewerModel`` is hashable and weak-referenceable on every supported
    version, so that is a guard rather than an expected path, and settings are not
    worth failing a file load over.
    """
    if viewer is None:
        return _default

    try:
        return _per_viewer[viewer]
    except KeyError:
        pass
    except TypeError:
        return _default

    settings = ND2Settings(use_physical_scale=_default.use_physical_scale)
    try:
        _per_viewer[viewer] = settings
    except TypeError:
        return _default
    return settings


def use_physical_scale(viewer: Any | None = None) -> bool:
    """Return the default Units radio state for new files in ``viewer``."""
    return get_settings(viewer).use_physical_scale


def set_use_physical_scale(value: bool, viewer: Any | None = None) -> None:
    """Set the default Units radio state for new files in ``viewer``.

    Seeds newly opened panels and newly browsed files without touching existing
    file rows, already-loaded layers, or drag-and-drop loads (which stay in
    pixels). Without a viewer this sets the process default, which newly seen
    viewers inherit. Viewers that already have settings are unaffected.
    """
    get_settings(viewer).use_physical_scale = bool(value)


def tracked_viewer_count() -> int:
    """Number of viewers currently holding their own settings."""
    return len(_per_viewer)


def reset_for_testing() -> None:
    """Drop every stored setting and restore the shipped defaults."""
    global _default
    _default = ND2Settings()
    _per_viewer.clear()
