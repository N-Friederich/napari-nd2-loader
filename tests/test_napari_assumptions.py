"""Pin the upstream napari behaviours that the display gallery and drop bridge rely on.

If a future napari release changes any of these contracts, CI turns red here
with a direct explanation instead of silently mixing gallery tiles or breaking
the drop/gallery event handoff:

1. Grid chunking groups layers by ``|stride|`` from the bottom (positive stride)
   or from the top (negative stride), matching ``_display._tile_of``, and hiding
   layers never re-packs visible layers across stride boundaries.
2. ``viewer.layers.events.inserted`` calls connected callbacks in oldest-first
   (FIFO) order.
3. Nested writes to ``viewer.grid`` made inside a grid event handler are
   deferred until the outer handler finishes rather than re-entering
   synchronously.
"""

from __future__ import annotations

import inspect

import numpy as np
from napari.components import ViewerModel

from napari_nd2_loader._display import _grid, _tile_of


def _grid_position(grid, index: int, layers) -> tuple[int, int]:
    """Call napari's ``grid.position`` across 0.7/0.8 (int) and 0.9+ (layers) APIs."""
    params = list(inspect.signature(grid.position).parameters.values())
    if len(params) >= 2 and params[1].name == "nlayers":
        return grid.position(index, len(layers))
    try:
        return grid.position(index, layers)
    except TypeError:
        return grid.position(index, len(layers))


def _make_six_layer_viewer() -> ViewerModel:
    viewer = ViewerModel()
    for i in range(6):
        viewer.add_image(np.zeros((4, 4), dtype=np.uint8), name=f"L{i}")
    return viewer


def test_grid_chunks_by_abs_stride_from_top_and_bottom() -> None:
    """Grid tiles match ``_display._tile_of`` for both negative and positive strides."""
    viewer = _make_six_layer_viewer()
    grid = _grid(viewer)
    grid.enabled = True
    grid.shape = (-1, -1)

    for stride in (-2, 2):
        grid.stride = stride
        n = len(viewer.layers)
        by_tile: dict[tuple[int, int], list[int]] = {}
        for idx in range(n):
            pos = _grid_position(grid, idx, viewer.layers)
            assert pos != (-1, -1)
            by_tile.setdefault(pos, []).append(idx)

        # Every pair in the same _tile_of bucket must share one grid tile,
        # and distinct buckets must land in distinct grid tiles.
        expected_groups: dict[int, list[int]] = {}
        for idx in range(n):
            expected_groups.setdefault(_tile_of(idx, n, stride), []).append(idx)

        assert sorted(by_tile.values()) == sorted(expected_groups.values()), (
            f"stride={stride}: napari grouped {by_tile}, expected {expected_groups}"
        )

        # Negative stride puts the top of the layer list (indices 5, 4) in tile (0, 0);
        # positive stride puts the bottom (indices 0, 1) in tile (0, 0).
        if stride < 0:
            assert _grid_position(grid, 5, viewer.layers) == (0, 0)
            assert _grid_position(grid, 4, viewer.layers) == (0, 0)
        else:
            assert _grid_position(grid, 0, viewer.layers) == (0, 0)
            assert _grid_position(grid, 1, viewer.layers) == (0, 0)


def test_hiding_layers_never_repacks_visible_layers_across_stride_chunks() -> None:
    """Visibility must never pull a layer from one stride chunk into another's tile.

    On napari 0.7/0.8 hidden layers keep their tile slot. On napari 0.9+ hidden
    layers return ``(-1, -1)`` and fully hidden chunks omit empty viewboxes. In
    both cases, every visible layer stays exclusively with members of its own
    original ``|stride|`` chunk, never merged with an adjacent position.
    """
    viewer = _make_six_layer_viewer()
    grid = _grid(viewer)
    grid.enabled = True
    grid.shape = (-1, -1)
    grid.stride = -2

    # Original chunks at stride=-2: {5, 4}, {3, 2}, {1, 0}.
    # Hide one channel from the top chunk and one from the bottom chunk.
    viewer.layers[4].visible = False
    viewer.layers[1].visible = False

    n = len(viewer.layers)
    visible_tiles: dict[tuple[int, int], set[int]] = {}
    for idx, layer in enumerate(viewer.layers):
        if not layer.visible:
            continue
        pos = _grid_position(grid, idx, viewer.layers)
        assert pos != (-1, -1)
        visible_tiles.setdefault(pos, set()).add(_tile_of(idx, n, -2))

    # No tile may hold visible layers from two different original chunks.
    for pos, chunks in visible_tiles.items():
        assert len(chunks) == 1, f"tile {pos} mixed original stride chunks {chunks}"
    # And the three visible chunks must remain in three distinct tiles.
    assert len(visible_tiles) == 3, visible_tiles

    # Hiding an entire middle chunk ({3, 2}) must still keep {5} and {0} separate.
    viewer.layers[3].visible = False
    viewer.layers[2].visible = False
    assert _grid_position(grid, 5, viewer.layers) != _grid_position(grid, 0, viewer.layers)


def test_inserted_callbacks_fire_oldest_first() -> None:
    """``viewer.layers.events.inserted`` dispatches callbacks in connection order."""
    viewer = ViewerModel()
    order: list[str] = []

    viewer.layers.events.inserted.connect(lambda _event: order.append("first"))
    viewer.layers.events.inserted.connect(lambda _event: order.append("second"))
    viewer.layers.events.inserted.connect(lambda _event: order.append("third"))

    viewer.add_image(np.zeros((4, 4), dtype=np.uint8), name="probe")

    assert order == ["first", "second", "third"]


def test_nested_grid_writes_defer_echoes_until_outer_handler_exits() -> None:
    """Nested writes on ``viewer.grid`` inside a handler echo after it exits.

    ``_display.py`` clears ``state.applying`` in ``finally`` and relies on
    ``state.intended`` matching the deferred echo that arrives right afterwards.
    """
    viewer = ViewerModel()
    grid = _grid(viewer)
    in_outer = False
    events: list[tuple[str, bool, bool, int]] = []

    def on_enabled(_event) -> None:
        nonlocal in_outer
        events.append(("enabled_enter", in_outer, bool(grid.enabled), int(grid.stride)))
        if not in_outer and grid.enabled:
            in_outer = True
            try:
                grid.stride = -3
                grid.enabled = False
            finally:
                in_outer = False
        events.append(("enabled_exit", in_outer, bool(grid.enabled), int(grid.stride)))

    def on_stride(_event) -> None:
        events.append(("stride", in_outer, bool(grid.enabled), int(grid.stride)))

    grid.events.enabled.connect(on_enabled)
    grid.events.stride.connect(on_stride)

    grid.enabled = True

    # Nothing may re-enter while in_outer is True.
    assert all(not nested for _kind, nested, _en, _st in events), events
    # The outer handler finished before the nested stride and enabled echoes arrived.
    outer_exit_idx = events.index(("enabled_exit", False, False, -3))
    deferred = events[outer_exit_idx + 1 :]
    assert deferred, f"expected deferred echoes after outer exit, got {events}"
    # Every deferred echo observes the final written state (enabled=False, stride=-3).
    assert all(en is False and st == -3 for _kind, _nested, en, st in deferred), deferred
