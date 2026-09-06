"""Lightweight fakes to exercise ND2ReaderWidget without a napari GL canvas.

Constructing a real ``napari.Viewer`` offscreen segfaults on some platforms
(its Qt GL canvas is unsupported), so these stand-ins provide just the viewer
and nd2 surface the widget touches. Bare Qt widgets themselves work offscreen.
"""

from __future__ import annotations

import types
from typing import NamedTuple

import numpy as np


class _Event:
    def __init__(self):
        self._cbs = []

    def connect(self, cb):
        self._cbs.append(cb)

    def disconnect(self, cb=None):
        if cb is None:
            self._cbs.clear()
        elif cb in self._cbs:
            self._cbs.remove(cb)

    def emit(self, value=None):
        """psygnal hands the callback an event, so a one-argument callback is the idiom.

        Callbacks taking no argument still work.
        """
        event = types.SimpleNamespace(value=value, source=self)
        for cb in list(self._cbs):
            try:
                cb(event)
            except TypeError:
                cb()


class _Dims:
    def __init__(self):
        self.events = types.SimpleNamespace(ndisplay=_Event())
        self.ndisplay = 2
        self.ndim = 3
        self.current_step = (0, 0, 0)


def _validate_rgb(data, rgb) -> None:
    """Raise what ``napari.layers.Image`` raises for data that cannot carry colour.

    napari 0.7.0 checks the dimensions and not the type, so this is deliberately
    not an isinstance check: a truthy non-bool is accepted and stored as given.
    What it rejects is ``rgb`` truthy against fewer than three dimensions, or a
    trailing axis that is not 3 or 4.
    """
    if not rgb:
        return
    shape = getattr(data, "shape", None)
    if shape is None:
        shape = np.asarray(data).shape
    if len(shape) < 3 or shape[-1] not in (3, 4):
        raise ValueError("'rgb' was set to True but data does not have suitable dimensions.")


class FakeLayer:
    def __init__(self, data, name=None, scale=None, axis_labels=None, metadata=None, rgb=False):
        _validate_rgb(data, rgb)
        self.data = data
        self.name = name
        self.scale = tuple(scale) if scale is not None else None
        self.axis_labels = tuple(axis_labels) if axis_labels is not None else None
        self.metadata = dict(metadata or {})
        # As given, not bool(rgb): napari stores the object it was handed, so
        # Image(..., rgb='yes').rgb is the string 'yes'.
        self.rgb = rgb if rgb is not None else False
        self.visible = True
        self.opacity = 1.0
        self.units = None

    @property
    def ndim(self):
        """Dimensions the layer presents. The RGB sample axis is not one of them."""
        raw = int(getattr(self.data, "ndim", np.asarray(self.data).ndim))
        return raw - 1 if self.rgb else raw


class _EmitterGroup(_Event):
    """Connectable as a group, and through its named sub-signals.

    napari's ``selection.events`` is a psygnal EmitterGroup: it answers to
    ``connect`` itself and carries ``changed``. The widget connects to the group.
    """

    def __init__(self):
        super().__init__()
        self.changed = _Event()
        # napari's LayerList.events carries these two, and the bridge and the
        # annotation warning both watch them.
        self.inserted = _Event()
        self.removed = _Event()

    def emit(self, value=None):
        self.changed.emit(value)
        super().emit(value)


class _Selection(list):
    def __init__(self):
        super().__init__()
        self.active = None
        self.events = _EmitterGroup()

    def _sync_active(self):
        """napari's Selection.active is the only selected layer, or None.

        Not "the last one still standing": with two layers selected napari
        reports None, and it reports None after a clear.
        """
        self.active = self[0] if len(self) == 1 else None

    def add(self, item):
        if item not in self:
            self.append(item)
        self._sync_active()
        self.events.emit(item)

    def clear(self):
        del self[:]
        self._sync_active()
        self.events.emit()

    def discard(self, item):
        """Drop ``item`` from the selection, as napari does when a layer is removed."""
        if item in self:
            self.remove(item)
        self._sync_active()
        self.events.emit(item)

    def select_only(self, item):
        """Make ``item`` the whole selection and the active layer.

        napari's own ``Selection.active`` setter does exactly this, and
        ``LayerList.insert`` calls it for every layer added, so a Load that adds
        layers and touches nothing else still leaves the newest one selected.
        """
        del self[:]
        self.append(item)
        self.active = item
        self.events.emit(item)


class FakeLayers(list):
    """As much of napari's ``LayerList`` as the widget depends on.

    It refuses what real napari refuses: two layers with the same name, a
    non-layer appended, and a removal that leaves the selection pointing at a
    layer no longer in the list.
    """

    def __init__(self):
        super().__init__()
        self.selection = _Selection()
        self.events = _EmitterGroup()

    def _unique_name(self, name):
        """napari renames a duplicate to ``name [1]``, ``name [2]`` and so on."""
        # napari names an unnamed layer after its type, so no layer is ever nameless.
        if name is None:
            name = "Image"
        existing = {layer.name for layer in self}
        if name not in existing:
            return name
        index = 1
        while f"{name} [{index}]" in existing:
            index += 1
        return f"{name} [{index}]"

    def append(self, item):
        if not isinstance(item, FakeLayer):
            raise TypeError(f"Cannot add object with type {type(item)} to TypedList expecting type FakeLayer")
        item.name = self._unique_name(item.name)
        super().append(item)
        # napari's LayerList emits on insert, and the GUI bridge watches that.
        self.events.inserted.emit(item)
        self.events.emit(item)

    def insert(self, index, item):
        if not isinstance(item, FakeLayer):
            raise TypeError(f"Cannot add object with type {type(item)} to TypedList expecting type FakeLayer")
        item.name = self._unique_name(item.name)
        super().insert(index, item)
        self.events.inserted.emit(item)
        self.events.emit(item)

    def __getitem__(self, key):
        """napari addresses layers by index and by name. So does this."""
        if isinstance(key, str):
            for layer in self:
                if layer.name == key:
                    return layer
            raise KeyError(key)
        return list.__getitem__(self, key)

    def __contains__(self, item):
        """napari answers for a layer and for a layer name."""
        if isinstance(item, str):
            return any(layer.name == item for layer in self)
        return any(layer is item for layer in self)

    def remove(self, item):
        for index, layer in enumerate(self):
            if layer is item:
                del self[index]
                self.selection.discard(item)
                self.events.removed.emit(item)
                self.events.emit(item)
                return
        raise ValueError("list.remove(x): x not in list")

    def pop(self, index=-1):
        item = super().pop(index)
        self.selection.discard(item)
        return item


class _Camera:
    """As much of napari's camera as the widget touches."""

    def __init__(self):
        self.angles = (0.0, 0.0, 90.0)
        self.zoom = 1.0


class _Grid:
    """napari's ``GridCanvas`` fields, with its defaults.

    On napari 0.7.0 the model fields are exactly ``enabled``, ``shape``,
    ``spacing`` and ``stride``, defaulting to False, (-1, -1), 0.0 and 1.
    """

    def __init__(self):
        self.enabled = False
        self.stride = 1
        self.shape = (-1, -1)
        self.spacing = 0.0


class FakeViewer:
    def __init__(self):
        self.dims = _Dims()
        self.layers = FakeLayers()
        self.grid = _Grid()
        # napari 0.7 reads the scale bar's unit from here and ignores
        # layer.units; 0.8 deprecates it and reads the layers instead.
        self.scale_bar = types.SimpleNamespace(visible=False, unit=None)
        self.camera = _Camera()
        self.reset_view_calls = 0
        self.window = types.SimpleNamespace(dock_widgets={})

    def reset_view(self):
        """napari refits the camera to the layer extents and straightens it."""
        self.reset_view_calls += 1
        self.camera.angles = (0.0, 0.0, 90.0)

    def add_image(self, data, name=None, scale=None, axis_labels=None, rgb=False, **kw):
        layer = FakeLayer(data, name=name, scale=scale, axis_labels=axis_labels, rgb=rgb)
        self.layers.append(layer)
        # napari selects each layer it adds and makes it active, and the widget
        # relies on that after a Load.
        self.layers.selection.select_only(layer)
        return layer


class _Voxel(NamedTuple):
    """nd2's ``VoxelSize`` is a NamedTuple in x, y, z order, so it unpacks and indexes."""

    x: float
    y: float
    z: float


class _ChannelName:
    def __init__(self, name):
        self.name = name


class _Volume:
    """nd2 reports axesCalibrated as (X, Y, Z), matching voxel_size()."""

    def __init__(self, axes_calibrated):
        self.axesCalibrated = axes_calibrated


class _ChannelMeta:
    def __init__(self, name, axes_calibrated):
        self.channel = _ChannelName(name)
        self.volume = _Volume(axes_calibrated)


class _Metadata:
    def __init__(self, channel_names, axes_calibrated=(True, True, True)):
        self.channels = [_ChannelMeta(n, axes_calibrated) for n in channel_names]


class _Attributes:
    """Describes the pixels the file actually serves, rather than a fixed 16 bits."""

    def __init__(self, dtype):
        self.bitsPerComponentInMemory = int(np.dtype(dtype).itemsize) * 8


class _FakeND2File:
    _data = None
    _axes = None
    _voxel = (2.0, 0.5, 0.5)
    _channel_names = ("GFP", "blank")
    _axes_calibrated = (True, True, True)
    is_legacy = False

    def __init__(self, path):
        self.path = path

    @property
    def sizes(self):
        """Axis names and sizes, with every size-1 axis dropped, as nd2 does.

        ``ND2File.sizes`` ends in ``{k: v for k, v in dims.items() if v != 1}``,
        and ``shape`` is built back out of ``sizes``, so a size-1 axis leaves
        both. The array this file serves is squeezed to match, or the widget
        would be handed more dimensions than it has axis names for.
        """
        return {axis: int(size) for axis, size in zip(self._axes, self._data.shape, strict=True) if size != 1}

    @property
    def _kept_axes(self):
        return tuple(axis for axis, size in zip(self._axes, self._data.shape, strict=True) if size != 1)

    @property
    def _served(self):
        """The array as nd2 would hand it over, without its size-1 axes."""
        keep = tuple(index for index, size in enumerate(self._data.shape) if size != 1)
        if len(keep) == self._data.ndim:
            return self._data
        return self._data.reshape(tuple(self._data.shape[i] for i in keep))

    @property
    def dtype(self):
        """``ND2File`` exposes this, so code that reads it can be driven here."""
        return self._data.dtype

    @property
    def components_per_channel(self):
        """nd2 puts an S axis in ``sizes`` only when this is 3, and its length is this."""
        return int(self.sizes.get("S", 1))

    @property
    def is_rgb(self):
        """``components_per_channel in (3, 4)``, which is nd2's own definition.

        True at 4 as well as 3, even though nd2 only emits an ``S`` axis at 3 and
        folds four components into ``C`` instead. That gap is why the widget
        cannot gate on ``is_rgb`` alone.
        """
        return self.components_per_channel in (3, 4)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def voxel_size(self):
        """``_voxel`` is given Z, Y, X. The real VoxelSize is X, Y, Z."""
        z, y, x = self._voxel
        return _Voxel(x=x, y=y, z=z)

    @property
    def metadata(self):
        c = self.sizes.get("C", 1)
        names = list(self._channel_names)[:c]
        while len(names) < c:
            names.append(f"ch{len(names)}")
        return _Metadata(names, self._axes_calibrated)

    @property
    def attributes(self):
        return _Attributes(self._data.dtype)

    def asarray(self):
        return self._served

    def to_dask(self, wrapper: bool = True, copy: bool = True):
        """Chunked the way nd2 chunks: one frame, and a frame is every channel.

        Measured against real files -- a PZCYX file comes back with chunksize
        (1, 1, C, Y, X). The plugin reads this to say what a lazy layer costs per
        displayed plane, so one chunk for the whole array would let a wrong
        answer pass.

        The two keyword arguments are real nd2's, with real nd2's defaults. A
        stand-in that omits them raises TypeError, which the widget reads as
        "this file cannot be read lazily" and answers with a modal dialog that
        nothing under pytest can dismiss, so the run hangs rather than fails.

        The values are accepted and ignored: this fake serves an in-memory array,
        so there is no resource to back and nothing to copy from.
        """
        import dask.array as da

        frame_axes = {"C", "Y", "X", "S"}
        served = self._served
        chunks = tuple(
            size if axis in frame_axes else 1 for axis, size in zip(self._kept_axes, served.shape, strict=True)
        )
        return da.from_array(served, chunks=chunks)


def make_nd2_class(
    data,
    axes,
    voxel=(2.0, 0.5, 0.5),
    channel_names=("GFP", "blank"),
    is_legacy=False,
    axes_calibrated=(True, True, True),
):
    return type(
        "PatchedND2File",
        (_FakeND2File,),
        {
            "_data": data,
            "_axes": tuple(axes),
            "_voxel": voxel,
            "_channel_names": channel_names,
            "is_legacy": is_legacy,
            "_axes_calibrated": axes_calibrated,
        },
    )


class _ND2Proxy:
    """Stands in for the ``nd2`` module, forwarding everything but ``ND2File``.

    ``monkeypatch.setattr(widget_module.nd2, "ND2File", fake)`` reaches through
    the widget's attribute to the shared ``nd2`` module object and rebinds it
    there, so the real library is mutated process-wide for the duration of the
    test. Patching the widget's own reference instead leaves ``nd2`` alone.
    """

    def __init__(self, real, nd2file):
        self._real = real
        self.ND2File = nd2file

    def __getattr__(self, name):
        return getattr(self._real, name)


def patch_nd2_file(monkeypatch, widget_module, nd2file) -> None:
    """Point the widget at ``nd2file`` without touching the real ``nd2`` module."""
    monkeypatch.setattr(widget_module, "nd2", _ND2Proxy(widget_module.nd2, nd2file))


def isolated_napari_config(tmp_path) -> dict[str, str]:
    """Environment that points napari at a throwaway settings file.

    Use this for anything that needs a non-default napari setting, and pass it to
    a SUBPROCESS. ``NAPARI_CONFIG`` is read once at
    ``napari/settings/_napari_settings.py:22``, when ``napari.settings`` is first
    imported, so setting it in a process that has already imported napari does
    nothing at all.

    Two things that are easy to get wrong, and both cost a real user's settings:

    * it names a FILE, not a directory, and napari raises NotImplementedError for
      anything whose suffix is not ``.yaml`` or ``.json``
    * without it, ``get_settings().experimental.async_ = True`` writes straight
      into the user's own settings file, and napari saves on assignment

    Args:
        tmp_path: A directory pytest will clean up.

    Returns:
        A dict to merge into ``os.environ`` for the child process.
    """
    import os

    return {**os.environ, "NAPARI_CONFIG": str(tmp_path / "settings.yaml"), "QT_QPA_PLATFORM": "offscreen"}
