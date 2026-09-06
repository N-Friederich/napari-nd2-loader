"""The stand-ins must fail wherever real napari and real nd2 fail.

A double more permissive than the object it stands for hides a defect behind a
green suite: a FakeLayer that accepts any ``rgb`` value, a FakeViewer whose
``add_image`` does not select, a selection signal with no ``connect`` at all.

So the doubles get their own tests, written against the real objects rather
than against what the doubles are believed to do. ``napari.layers.Image`` and
``napari.components.LayerList`` construct with no Qt and no canvas, so every
comparison here is against the real thing.
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Image
from napari.components import ViewerModel

from ._fakes import FakeLayer, FakeLayers, FakeViewer, make_nd2_class


class TestRgbValidation:
    """``rgb=True`` must be rejected on data that cannot carry colour."""

    @pytest.mark.parametrize(
        ("label", "shape", "rgb", "ndim"),
        [
            ("2d", (8, 8), True, None),
            ("trailing-2", (8, 8, 2), True, None),
            ("trailing-5", (8, 8, 5), True, None),
            ("trailing-3", (8, 8, 3), True, 2),
            ("trailing-4", (8, 8, 4), True, 2),
            ("truthy-non-bool", (8, 8, 3), "yes", 2),
            ("rgb-false", (8, 8, 3), False, 3),
        ],
    )
    def test_the_fake_rejects_them_too(self, label, shape, rgb, ndim) -> None:
        """Real napari beside the fake, so a napari change is visible here.

        ``ndim`` None means both refuse the shape. napari validates the
        dimensions, not the type, so a truthy non-bool is accepted and the fake
        must not be stricter; with ``rgb=False`` the trailing axis stays a
        dimension.
        """
        data = np.zeros(shape, np.uint8)
        if ndim is None:
            with pytest.raises(ValueError, match="suitable dimensions"):
                Image(data, rgb=rgb)
            with pytest.raises(ValueError, match="suitable dimensions"):
                FakeLayer(data, rgb=rgb)
        else:
            assert Image(data, rgb=rgb).ndim == ndim
            assert FakeLayer(data, rgb=rgb).ndim == ndim


class TestLayerListSemantics:
    """The widget names layers and removes them, so both have to behave."""

    def test_a_duplicate_name_is_uniquified(self) -> None:
        """A duplicate gets a suffix, an unnamed layer is named after its type,
        and a non-layer is refused. napari cannot produce a nameless layer, so
        neither may the fake, or every message falling back on a layer name
        prints None.
        """
        real = ViewerModel()
        real.add_image(np.zeros((4, 4)), name="dup")
        real.add_image(np.zeros((4, 4)), name="dup")
        real.add_image(np.zeros((4, 4)))
        real.add_image(np.zeros((4, 4)))
        assert [layer.name for layer in real.layers] == ["dup", "dup [1]", "Image", "Image [1]"]

        fake = FakeLayers()
        fake.append(FakeLayer(np.zeros((4, 4)), name="dup"))
        fake.append(FakeLayer(np.zeros((4, 4)), name="dup"))
        fake.append(FakeLayer(np.zeros((4, 4))))
        fake.append(FakeLayer(np.zeros((4, 4))))
        assert [layer.name for layer in fake] == ["dup", "dup [1]", "Image", "Image [1]"]

        with pytest.raises(TypeError):
            real.layers.append("not a layer")
        with pytest.raises(TypeError):
            fake.append("not a layer")

    def test_removal_drops_the_layer_and_clears_it_from_the_selection(self) -> None:
        fake = FakeLayers()
        first = FakeLayer(np.zeros((4, 4)), name="one")
        second = FakeLayer(np.zeros((4, 4)), name="two")
        fake.append(first)
        fake.append(second)
        fake.selection.select_only(second)
        fake.remove(second)
        assert list(fake) == [first]
        assert second not in fake.selection
        assert fake.selection.active is not second


class TestSelectionEvents:
    """The widget connects to the selection on construction. That must be real."""

    def test_the_whole_events_group_is_connectable(self) -> None:
        """The widget connects to ``selection.events`` itself, not to ``.changed``.

        Real napari beside the fake, with the same callback shape for both,
        deliberately. Connecting `lambda e` to napari and `lambda *a` to the fake
        hides the divergence worth catching: psygnal delivers an event, so a
        one-argument callback is the napari idiom, and a stand-in that calls its
        callbacks with nothing makes that idiom raise.
        """
        real_seen: list = []
        real = ViewerModel()
        real.layers.selection.events.connect(lambda e: real_seen.append(e))
        real.add_image(np.zeros((4, 4)))
        assert real_seen, "real napari emits on selection change"

        fake_seen: list = []
        fake = FakeViewer()
        fake.layers.selection.events.connect(lambda e: fake_seen.append(e))
        fake.add_image(np.zeros((4, 4)))
        assert fake_seen, "the fake must emit too, or the widget's listener is untested"


class TestNd2StandIn:
    """The nd2 stand-in must not describe files nd2 cannot produce."""

    def test_size_one_axes_are_omitted_the_way_real_nd2_omits_them(self) -> None:
        """A size-1 axis leaves ``sizes`` and the served array alike.

        ``shape`` is derived from ``sizes`` in nd2, so the two can never
        disagree: ``_coord_shape`` and ``_frame_shape`` both read ``self.sizes``,
        and ``sizes`` ends in ``{k: v for k, v in dims.items() if v != 1}``. A
        stand-in that drops the axis from ``sizes`` alone would hand the widget
        an array it cannot line up against its own axis names.
        """
        cls = make_nd2_class(np.zeros((1, 4, 8, 6), np.uint16), ("T", "Z", "Y", "X"))
        opened = cls("x.nd2")
        assert "T" not in opened.sizes
        assert list(opened.sizes) == ["Z", "Y", "X"]
        assert opened.asarray().shape == tuple(opened.sizes.values()) == (4, 8, 6)
        assert opened.to_dask().shape == (4, 8, 6)

    @pytest.mark.parametrize(("dtype", "bits"), [(np.uint8, 8), (np.uint16, 16), (np.float32, 32)])
    def test_attributes_describe_the_dtype_actually_served(self, dtype, bits) -> None:
        cls = make_nd2_class(np.zeros((4, 8, 6), dtype), ("Z", "Y", "X"))
        opened = cls("x.nd2")
        assert opened.attributes.bitsPerComponentInMemory == bits
        assert opened.dtype == dtype

    def test_voxel_size_behaves_like_the_real_namedtuple(self) -> None:
        # nd2's own VoxelSize lives in nd2._util, not in nd2.structures. Imported
        # from structures it is None, and the clause below then pins nothing.
        from nd2._util import VoxelSize

        cls = make_nd2_class(np.zeros((4, 8, 6), np.uint16), ("Z", "Y", "X"), voxel=(2.0, 0.5, 0.25))
        voxel = cls("x.nd2").voxel_size()
        assert (voxel.x, voxel.y, voxel.z) == (0.25, 0.5, 2.0)
        # The real one is a NamedTuple, so it unpacks and indexes in x, y, z order.
        assert issubclass(VoxelSize, tuple) and VoxelSize._fields == ("x", "y", "z"), "nd2 changed VoxelSize"
        assert isinstance(voxel, tuple), "the stand-in has to be a tuple too, not merely iterable"
        x, y, z = voxel
        assert (x, y, z) == (0.25, 0.5, 2.0)
        assert voxel[0] == 0.25


class TestSelectionActiveTracksNapari:
    """``active`` is the only selected layer, or None. Not the last one standing."""

    def _both(self):
        real = ViewerModel()
        r1 = real.add_image(np.zeros((4, 4)), name="one")
        r2 = real.add_image(np.zeros((4, 4)), name="two")
        fake = FakeViewer()
        f1 = fake.add_image(np.zeros((4, 4)), name="one")
        f2 = fake.add_image(np.zeros((4, 4)), name="two")
        return (real, r1, r2), (fake, f1, f2)

    def test_two_selected_layers_mean_no_active_layer(self) -> None:
        """So does a cleared selection, and so does a removal that leaves
        several layers still selected.
        """
        (real, r1, _), (fake, f1, _) = self._both()
        real.layers.selection.add(r1)
        fake.layers.selection.add(f1)
        assert real.layers.selection.active is None
        assert fake.layers.selection.active is None

        real.layers.selection.clear()
        fake.layers.selection.clear()
        assert real.layers.selection.active is None
        assert fake.layers.selection.active is None

        r3 = real.add_image(np.zeros((4, 4)), name="three")
        f3 = fake.add_image(np.zeros((4, 4)), name="three")
        for layer in list(real.layers):
            real.layers.selection.add(layer)
        for layer in list(fake.layers):
            fake.layers.selection.add(layer)
        real.layers.remove(r3)
        fake.layers.remove(f3)
        assert real.layers.selection.active is None
        assert fake.layers.selection.active is None


class TestRgbIsStoredAsGiven:
    def test_the_fake_does_the_same_rather_than_laundering_it(self) -> None:
        """napari stores the object it was handed, and so must the fake:
        bool(rgb) would let `assert layer.rgb is True` pass for any truthy value.
        """
        assert Image(np.zeros((8, 8, 3), np.uint8), rgb="yes").rgb == "yes"
        assert FakeLayer(np.zeros((8, 8, 3), np.uint8), rgb="yes").rgb == "yes"
        assert FakeLayer(np.zeros((8, 8, 3), np.uint8), rgb=True).rgb is True
        assert FakeLayer(np.zeros((8, 8), np.uint8)).rgb is False

    def test_add_image_carries_rgb_to_the_layer_it_makes(self) -> None:
        """The route the widget actually uses. Every test above builds the layer
        by hand, so a viewer that takes ``rgb`` and drops it passes them all while
        the whole colour path runs through ``add_image``. The refusal has to
        survive the same trip: dropping ``rgb`` turns a shape napari rejects into
        a silently greyscale layer.
        """
        real = ViewerModel().add_image(np.zeros((8, 8, 3), np.uint8), rgb=True)
        fake = FakeViewer().add_image(np.zeros((8, 8, 3), np.uint8), rgb=True)
        assert (real.rgb, real.ndim) == (True, 2)
        assert (fake.rgb, fake.ndim) == (True, 2), "add_image dropped rgb on the way to the layer"
        with pytest.raises(ValueError, match="suitable dimensions"):
            ViewerModel().add_image(np.zeros((8, 8, 5), np.uint8), rgb=True)
        with pytest.raises(ValueError, match="suitable dimensions"):
            FakeViewer().add_image(np.zeros((8, 8, 5), np.uint8), rgb=True)


class TestTheStandInsMatchRealNd2sSignature:
    """A stand-in stricter than the library is as bad as one more permissive.

    The plugin calls ``to_dask(wrapper=False, copy=True)``. A stand-in taking no
    arguments raises TypeError, which the widget reads as "this file cannot be
    read lazily" and answers with a modal dialog that has a QApplication to sit
    on under pytest and nothing to dismiss it, so the run hangs instead of
    failing. This finds such a stand-in rather than leaving it to be found by
    hand.
    """

    @staticmethod
    def _parameters(func) -> dict:
        import inspect

        return dict(inspect.signature(func).parameters)

    def test_the_shared_fake_takes_what_real_nd2_takes(self) -> None:
        import nd2

        from ._fakes import _FakeND2File

        real = self._parameters(nd2.ND2File.to_dask)
        fake = self._parameters(_FakeND2File.to_dask)

        assert set(real) == set(fake), f"real {sorted(real)} against fake {sorted(fake)}"
        for name, parameter in real.items():
            assert fake[name].default == parameter.default, f"{name} defaults differ"

    @staticmethod
    def _accepts(args) -> bool:
        """Whether this argument list would take real nd2's two keywords.

        Every place they can be declared, because ``def to_dask(self, *,
        wrapper=True, copy=True)`` is the correct spelling and reading
        ``args.args`` alone calls it an offender.

        ``*args`` is NOT enough. The package calls ``to_dask(**LAZY_KWARGS)``, so
        a stand-in declared ``def to_dask(self, *args)`` raises TypeError on the
        first keyword. Only ``**kwargs`` or the two names themselves will do,
        which is what real nd2 declares.
        """
        names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
        return bool(args.kwarg) or {"wrapper", "copy"} <= names

    def test_every_to_dask_stand_in_in_the_suite_accepts_them(self) -> None:
        """Including the ones defined inside a test, which is where they hide.

        Eight forms, because a stand-in can reach ``to_dask`` by any of them: a
        plain ``def``, a ``def`` assigned by name, a lambda, ``staticmethod(fn)``,
        ``staticmethod(lambda ...)``, ``functools.partial(fn, ...)``, the
        annotated ``to_dask: Any = fn`` (an ``ast.AnnAssign``, not an
        ``ast.Assign``), and ``def to_dask(self, *args)``.
        """
        import ast
        import pathlib

        offenders = []
        for path in sorted(pathlib.Path(__file__).resolve().parent.glob("*.py")):
            tree = ast.parse(path.read_text())

            aliased: set[str] = set()

            def _consider(value, where, *, _offenders=offenders, _aliased=aliased, _path=path):
                """One thing assigned to ``.to_dask``, however deeply wrapped."""
                if isinstance(value, ast.Name):
                    _aliased.add(value.id)
                elif isinstance(value, ast.Lambda):
                    if not self._accepts(value.args):
                        _offenders.append(f"{_path.name}:{where} a lambda assigned to .to_dask")
                elif isinstance(value, ast.Call):
                    # staticmethod(fn), functools.partial(fn, ...), and anything
                    # else that wraps a callable. Recursive, because
                    # staticmethod(lambda ...) wraps a lambda and not a name.
                    for argument in value.args:
                        _consider(argument, getattr(argument, "lineno", where))

            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                else:
                    continue
                # Both spellings. `Fake.to_dask = fn` outside the class is an
                # Attribute, `to_dask = fn` in the class body is a Name, and the
                # second is the one people actually write.
                if not any(
                    (isinstance(t, ast.Attribute) and t.attr == "to_dask")
                    or (isinstance(t, ast.Name) and t.id == "to_dask")
                    for t in targets
                ):
                    continue
                if node.value is not None:
                    _consider(node.value, node.value.lineno)

            functions = (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
            for node in functions:
                if node.name != "to_dask" and node.name not in aliased:
                    continue
                if not self._accepts(node.args):
                    offenders.append(f"{path.name}:{node.lineno} {node.name}")

        assert offenders == [], "these stand-ins do not accept real nd2's to_dask arguments:\n  " + "\n  ".join(
            offenders
        )
