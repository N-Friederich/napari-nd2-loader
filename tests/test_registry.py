"""Ownership is object identity, because metadata is forgeable.

napari's Duplicate Layer and Split Stack copy ``layer.metadata`` verbatim, load
id included, so a copy of one of our layers carries a perfect forgery of our own
mark. Every test here that rejects something rejects it on identity, and each one
runs against a real ``ViewerModel`` rather than a stand-in.
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest
from napari.layers import Image
from napari.components import ViewerModel

from napari_nd2_loader._registry import (
    METADATA_KEY,
    LayerRecord,
    LoadRegistry,
    _Group,
    tickets,
    registry,
    new_load_id,
)


@pytest.fixture
def loaded():
    """A viewer with one two-layer load registered."""
    viewer = ViewerModel()
    registry = LoadRegistry()
    load_id = new_load_id()
    layers = [viewer.add_image(np.zeros((4, 4), np.uint16), name=f"sample_ch{i}") for i in range(2)]
    for index, layer in enumerate(layers):
        layer.metadata[METADATA_KEY] = LayerRecord(
            load_id=load_id,
            source_path="/data/sample.nd2",
            position_index=0,
            channel_index=index,
            coordinate_mode="pixel",
        ).as_dict()
    registry.register(viewer, load_id, layers, snapshot={"sizes": {"C": 2, "Y": 4, "X": 4}})
    return viewer, registry, load_id, layers


class TestItRecognisesItsOwn:
    def test_the_layers_of_a_load_resolve(self, loaded) -> None:
        viewer, registry, load_id, layers = loaded
        assert registry.layers_of(viewer, load_id) == layers
        assert registry.groups(viewer) == [load_id]
        assert all(registry.owns(viewer, layer) for layer in layers)
        assert registry.load_id_of(viewer, layers[1]) == load_id, "the id resolves from any one of its layers"


class TestTheFourRejections:
    """A duplicate, a split-stack child, a hand-written forgery and a plain layer.

    The first three carry our metadata and none of them is ours. They are one
    test rather than four because ``load_id_of`` never reads metadata: every
    shape of forgery, and a layer with no metadata at all, is rejected by the
    same ``ref() is layer`` loop.
    """

    def test_a_duplicated_layer_is_not_ours(self, loaded) -> None:
        """napari's Duplicate Layer and Split Stack copy metadata verbatim, load id included."""
        viewer, registry, load_id, layers = loaded
        from copy import deepcopy

        copy = viewer.add_image(
            np.zeros((4, 4), np.uint16), name="sample_ch0 copy", metadata=deepcopy(layers[0].metadata)
        )

        assert copy.metadata[METADATA_KEY]["load_id"] == load_id, "the forgery has to be real for this to mean anything"
        assert registry.owns(viewer, copy) is False
        assert registry.load_id_of(viewer, copy) is None
        assert copy not in registry.layers_of(viewer, load_id)

        # A record written by hand and a layer with no record reach the same line.
        forger = viewer.add_image(
            np.zeros((4, 4), np.uint16),
            name="someone_elses",
            metadata={METADATA_KEY: {"load_id": load_id, "source_path": "/data/sample.nd2"}},
        )
        plain = viewer.add_image(np.zeros((4, 4), np.uint16), name="plain")

        assert registry.owns(viewer, forger) is False
        assert registry.owns(viewer, plain) is False
        assert len(registry.layers_of(viewer, load_id)) == 2, "nothing added beside the load joined its group"


class TestIdentitySurvivesWhatIdentityShould:
    """Renaming and reordering do not make a new object, so they change nothing.

    An identity registry cannot see a name or a position, which is the point of
    using one: a renamed or reordered layer is still ours and its group is still
    intact.
    """

    def test_a_reordered_list_leaves_the_group_intact(self, loaded) -> None:
        viewer, registry, load_id, layers = loaded
        layers[0].name = "renamed by hand"
        assert registry.owns(viewer, layers[0]) is True
        assert registry.layers_of(viewer, load_id) == layers

        viewer.layers.move(0, 2)
        resolved = registry.layers_of(viewer, load_id)
        assert set(map(id, resolved)) == set(map(id, layers))
        assert resolved == list(viewer.layers), "resolution follows viewer order"


class TestLifetime:
    def test_a_layer_the_user_deleted_leaves_the_group(self, loaded) -> None:
        """A removed layer is not collected on napari 0.7, so membership decides.

        With the last layer gone the group goes with it. ``adopt`` restarts a
        gone group and ``_resolve_load_group`` indexes ``groups()[-1]``, so one
        lingering empty would be re-entered rather than restarted.
        """
        viewer, registry, load_id, layers = loaded
        viewer.layers.remove(layers[0])

        assert registry.layers_of(viewer, load_id) == [layers[1]]
        assert registry.groups(viewer) == [load_id]

        viewer.layers.remove(layers[1])

        assert registry.layers_of(viewer, load_id) == []
        assert registry.groups(viewer) == []

    def test_the_registry_keeps_no_viewer_alive(self) -> None:
        registry = LoadRegistry()
        viewer = ViewerModel()
        layer = viewer.add_image(np.zeros((4, 4), np.uint16), name="x")
        registry.register(viewer, new_load_id(), [layer])
        viewer_ref = weakref.ref(viewer)

        del viewer, layer
        for _ in range(3):
            gc.collect()

        assert viewer_ref() is None, "the registry kept the viewer alive"

    def test_the_registry_keeps_no_layer_alive(self) -> None:
        """The viewer is held alive deliberately, so the group is still there.

        Dropping it too would answer nothing: the WeakKeyDictionary takes the
        whole entry with it, weak references and strong.

        The layer is registered without being added to the viewer, because a
        layer the viewer has held is no measurement of the registry's grip:
        napari's own Selection and the layer's slicing state go on referring to
        a layer the user removed.
        """
        registry = LoadRegistry()
        viewer = ViewerModel()
        layer = Image(np.zeros((4, 4), np.uint16), name="x")
        load_id = new_load_id()
        registry.register(viewer, load_id, [layer])
        layer_ref = weakref.ref(layer)

        del layer
        for _ in range(3):
            gc.collect()

        assert layer_ref() is None, "the registry kept a layer alive"
        assert registry.layers_of(viewer, load_id) == [], "the entry outlived the layer it described"

    def test_two_viewers_do_not_see_each_other(self, loaded) -> None:
        _, registry, load_id, layers = loaded
        other = ViewerModel()
        assert registry.layers_of(other, load_id) == []
        assert registry.groups(other) == []
        assert registry.owns(other, layers[0]) is False

    def test_forget_drops_a_load(self, loaded) -> None:
        viewer, registry, load_id, layers = loaded
        registry.forget(viewer, load_id)
        assert registry.groups(viewer) == []
        assert registry.owns(viewer, layers[0]) is False


class TestOurLayers:
    def test_a_viewer_that_will_not_say_yields_nothing(self) -> None:
        class _Hostile:
            @property
            def layers(self):
                raise AttributeError("no layers here")

        registry = LoadRegistry()
        assert registry.our_layers(_Hostile()) == []


class TestLoadIds:
    def test_they_do_not_collide_across_a_module_reload(self) -> None:
        import importlib

        import napari_nd2_loader._registry as module

        first = {new_load_id() for _ in range(50)}
        try:
            importlib.reload(module)
            second = {module.new_load_id() for _ in range(50)}
        finally:
            # reload() replaces this module's `registry` and `tickets` with new
            # instances for the whole process, while _bridge, _files, _widget and
            # this file all do `from ._registry import registry` and go on holding
            # the originals. Anything reaching the singletons by attribute
            # would then talk to a different registry from the one under test.
            module.registry = registry
            module.tickets = tickets

        assert not (first & second)
        assert len(first | second) == 100

    def test_the_record_round_trips_as_plain_data(self) -> None:
        record = LayerRecord("id", "/data/x.nd2", 1, 2, "physical", "GFP")
        assert record.as_dict() == {
            "load_id": "id",
            "source_path": "/data/x.nd2",
            "position_index": 1,
            "channel_index": 2,
            "coordinate_mode": "physical",
            "channel_name": "GFP",
            "blending": "",
            "colormap": "",
        }


class TestTheWidgetDecidesOwnershipByIdentity:
    """The same rule through the widget, driven against a real ViewerModel.

    `_resolve_load_group` decides group membership on identity, so a layer
    carrying a copy of our metadata is not a group member and the units buttons
    do not act on it.
    """

    def _loaded(self, qtbot, monkeypatch):
        import napari_nd2_loader._widget as widget_module
        from napari_nd2_loader._widget import ND2ReaderWidget

        from ._fakes import make_nd2_class, patch_nd2_file

        patch_nd2_file(
            monkeypatch,
            widget_module,
            make_nd2_class(np.zeros((2, 4, 6), np.uint16), ("C", "Y", "X"), channel_names=("a", "b")),
        )
        viewer = ViewerModel()
        widget = ND2ReaderWidget(viewer)
        qtbot.addWidget(widget)
        widget.set_path("/data/sample.nd2")
        widget._set_all_channels(True)
        widget._memory_eager_radio.setChecked(True)
        widget._notify = lambda _m: None
        widget._load_into_napari()
        return widget, viewer

    def test_a_load_resolves_as_its_own_group(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        group = widget._resolve_load_group()
        assert group.status == "ok"
        assert len(group.layers) == 2

        viewer.layers[0].name = "renamed by hand"
        assert len(widget._resolve_load_group().layers) == 2, "a rename makes no new object"

    def test_the_units_buttons_do_not_touch_a_duplicate(self, qtbot, monkeypatch) -> None:
        """The forgery napari itself produces, and both halves of the rule.

        The mechanism is that ``_plugin_layers`` leaves the duplicate out; the
        user-visible half is that the units buttons do not rescale it with the
        group.
        """
        from copy import deepcopy

        widget, viewer = self._loaded(qtbot, monkeypatch)
        copy = viewer.add_image(
            np.zeros((4, 6), np.uint16), name="duplicate", metadata=deepcopy(viewer.layers[0].metadata)
        )
        assert copy.metadata[METADATA_KEY]["load_id"] == viewer.layers[0].metadata[METADATA_KEY]["load_id"]
        assert widget._plugin_layers() == list(viewer.layers[:2])
        assert copy not in widget._plugin_layers()

        copy.scale = (3.0, 3.0)
        viewer.layers.selection.select_only(viewer.layers[0])

        widget._units_physical_radio.setChecked(True)
        widget._update_into_napari()

        assert tuple(copy.scale) == (3.0, 3.0), "a duplicate was rescaled with the group"

    def test_a_second_load_is_a_second_group(self, qtbot, monkeypatch) -> None:
        widget, viewer = self._loaded(qtbot, monkeypatch)
        first = list(viewer.layers)
        widget._load_into_napari()

        assert len(viewer.layers) == 4
        ids = {layer.metadata[METADATA_KEY]["load_id"] for layer in viewer.layers}
        assert len(ids) == 2, "two loads must be two groups"
        viewer.layers.selection.select_only(first[0])
        assert widget._resolve_load_group().layers == first

    def test_a_rolled_back_load_leaves_no_registry_entry(self, qtbot, monkeypatch) -> None:
        """The failure branch has to run with layers really in the viewer.

        An add_image that raises on its FIRST call adds nothing, so the rollback
        walks an empty list, no id reaches ``registry.register``, and a count of
        layers present cannot move. This one inserts a layer and raises on the
        second, then asks the registry rather than the viewer.
        """
        widget, viewer = self._loaded(qtbot, monkeypatch)
        groups_before = set(registry.groups(viewer))
        layers_before = list(viewer.layers)
        selection_before = (list(viewer.layers.selection), viewer.layers.selection.active)
        real, calls, inserted = type(viewer).add_image, {"n": 0}, []

        def _insert_then_raise(self, *a, **k):
            calls["n"] += 1
            inserted.append(real(self, *a, **k))
            if calls["n"] == 2:
                raise RuntimeError("a listener on layers.events.inserted raised")
            return inserted[-1]

        monkeypatch.setattr(type(viewer), "add_image", _insert_then_raise, raising=True)
        widget._load_into_napari()

        assert calls["n"] == 2, "the load must reach the failure branch with a layer already added"
        for orphan in inserted:
            assert registry.load_id_of(viewer, orphan) is None, "a rolled-back layer is owned by nobody"
        assert set(registry.groups(viewer)) == groups_before, "a failed load left a group behind"
        assert list(viewer.layers) == layers_before, "an inserted-then-failed layer was left behind"
        assert (list(viewer.layers.selection), viewer.layers.selection.active) == selection_before

    def test_the_record_describes_where_the_layer_came_from(self, qtbot, monkeypatch) -> None:
        _, viewer = self._loaded(qtbot, monkeypatch)
        records = [layer.metadata[METADATA_KEY] for layer in viewer.layers]
        # By channel, not by list index: the list is ordered so channel 0 sits on
        # top, which puts it LAST in viewer.layers.
        record = next(r for r in records if r["channel_index"] == 1)
        from napari_nd2_loader._core import absolute_path

        assert record["source_path"] == absolute_path("/data/sample.nd2"), "the path set_path stored, on any platform"
        assert record["position_index"] == 0
        assert record["coordinate_mode"] in {"pixel", "physical"}
        assert sorted(r["channel_index"] for r in records) == [0, 1], "every channel is described"


class TestABulkRemovalDoesNotOutrunTheParking:
    """A look must not discard what that same look just parked.

    A hundred positions of four channels is four hundred layers, which is an
    ordinary ND2, and every one of them can be parked at once by a single bulk
    removal while all of them are on their way back.

    Driven at ``_Group.keep_only`` with stand-in layers, because the property is
    about the parking and four hundred real napari Image layers cost a minute.
    ``tests/test_state_after_updates.py`` covers the same group through the real
    button at a size the suite can afford.
    """

    class _Layer:
        """Weak-referenceable, which is all the parking asks of a layer."""

        __slots__ = ("__weakref__", "name")

        def __init__(self, name: str) -> None:
            self.name = name

    def _group(self, count: int) -> tuple[_Group, list]:
        layers = [self._Layer(f"L{index:03d}") for index in range(count)]
        group = _Group()
        group.refs = [weakref.ref(layer) for layer in layers]
        group.data = [None] * count
        group.recipes = [f"recipe-{index}" for index in range(count)]
        return group, layers

    @pytest.mark.parametrize("count", [255, 256, 257, 400])
    def test_every_layer_comes_back_from_a_removal_of_any_size(self, count) -> None:
        group, layers = self._group(count)

        # Out together, which is what a whole-list assignment or a reorder of the
        # selection does, with the look this plugin's own listener makes.
        group.keep_only(set())
        assert len(group.released) == count, "the look threw away what it had just parked"

        group.keep_only({id(layer) for layer in layers})

        assert len(group.refs) == count
        assert group.recipes == [f"recipe-{index}" for index in range(count)]
        assert group.released == []

    def test_the_parking_is_bounded_by_staleness_rather_than_by_a_count(self) -> None:
        """What stops the parking growing without bound.

        A layer nobody holds any more is collected, so its entry goes stale and
        the next look reaps it. Three hundred adopt-and-forget cycles therefore
        leave a parking of nearly nothing.
        """
        group, layers = self._group(1)

        for index in range(300):
            extra = self._Layer(f"X{index}")
            group.refs.append(weakref.ref(extra))
            group.data.append(None)
            group.recipes.append(None)
            group.keep_only({id(layers[0])})
            del extra  # nobody holds it, which is a layer really deleted
            group.keep_only({id(layers[0])})

        assert group.released == [], "entries for collected layers were not reaped"
        assert len(group.refs) == 1

    def test_a_layer_is_never_parked_twice(self) -> None:
        """Repeated looks leave one entry per layer, not one per look."""
        group, layers = self._group(300)

        for _ in range(4):
            group.keep_only(set())

        parked = [ref() for ref, _data, _recipe in group.released]
        assert len(parked) == len({id(layer) for layer in parked}) == 300
        assert {id(layer) for layer in parked} == {id(layer) for layer in layers}


class TestWhatTakingALayerOverMeansHere:
    """The guarantee is about the OBJECT, because identity is what is compared.

    Both of ``data_replaced``'s exits compare the OBJECT. Replacing the array
    gives a different object and is seen. Writing into the array keeps the same
    object and is not, however much of it changes. The difference decides whether
    Update deletes or overwrites a layer somebody has been working on, so both
    are pinned.

    WHICH exit answers is worth naming. The recorded array is held WEAKLY and the
    layer usually holds the only strong reference to it, so ``layer.data = other``
    kills that weak reference and the dead-weakref branch answers every
    replacement. The identity line below it answers only when somebody ELSE is
    still holding the array, which is what
    ``test_a_view_kept_alive_elsewhere_still_reaches_the_identity_line`` is for.
    """

    @pytest.fixture
    def owned(self):
        viewer = ViewerModel()
        own = LoadRegistry()
        layer = viewer.add_image(np.zeros((4, 5, 6), np.uint16), name="owned")
        own.adopt(viewer, new_load_id(), [layer])
        assert own.data_replaced(viewer, layer) is False, "nothing has happened yet"
        return own, viewer, layer

    def test_replacing_the_array_is_seen(self, owned) -> None:
        """A copy of the same values first, because it is not the values that are compared.

        The copy has to be the FIRST replacement: it is the only case where the
        new array equals the recorded one, so it alone separates "object changed"
        from "values changed". The fresh array after it takes the same exit.
        """
        own, viewer, layer = owned

        layer.data = layer.data.copy()
        assert own.data_replaced(viewer, layer) is True

        layer.data = np.full((4, 5, 6), 7, np.uint16)
        assert own.data_replaced(viewer, layer) is True

    @pytest.mark.parametrize(
        "write",
        [
            pytest.param(lambda arr: arr.__setitem__(Ellipsis, 9999), id="every element"),
            pytest.param(lambda arr: arr.__setitem__((0, 0), 12345), id="one element"),
            pytest.param(lambda arr: arr.__imul__(2), id="in place multiply"),
            pytest.param(lambda arr: np.copyto(arr, np.full((4, 5, 6), 3, np.uint16)), id="copyto"),
        ],
    )
    def test_writing_into_the_array_is_not_seen(self, owned, write) -> None:
        """Including the sharp case: every pixel different and the layer still ours.

        The layer then holds nothing the file ever contained and the plugin will
        treat it as its own, so unticking that channel deletes the user's work
        and a resample writes over it.
        """
        own, viewer, layer = owned
        original = layer.data

        write(layer.data)

        assert layer.data is original, "the point of these four is that the object does not change"
        assert own.data_replaced(viewer, layer) is False
        assert own.owns(viewer, layer) is True

    def test_a_view_kept_alive_elsewhere_still_reaches_the_identity_line(self, owned) -> None:
        """The only test that exercises the second exit at all.

        Hold the plugin's own array from outside the layer, so the recorded weak
        reference stays alive, then put a different array in the layer. The
        dead-weakref branch cannot answer, and the identity comparison has to.
        Putting our own array back is the other side of the same line, and both
        directions in sequence are what pin it: ``return False`` passes the
        second alone and ``return True`` the first.
        """
        own, viewer, layer = owned
        ours = layer.data  # a strong reference from outside the layer

        layer.data = np.full((4, 5, 6), 7, np.uint16)

        assert ours is not None, "the point is that the recorded weak reference is still alive"
        assert own.data_replaced(viewer, layer) is True

        layer.data = ours
        assert own.data_replaced(viewer, layer) is False
