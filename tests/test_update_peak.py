"""What an Update holds at its worst moment.

Prepare-first means the old layers still hold their pixels while the new ones are
being built, so the peak is the sum and not either half. One axis varied,
everything else held, on every axis there is.
"""

from __future__ import annotations

import numpy as np
import pytest

from napari_nd2_loader._core import lazy_costs, update_peak

SIZES = {"P": 4, "T": 5, "Z": 3, "C": 2, "Y": 8, "X": 16}
AXES = ["P", "T", "Z", "C", "Y", "X"]
DTYPE = np.dtype(np.uint16)
#: One layer is everything but P and C: T x Z x Y x X.
PER_LAYER = 5 * 3 * 8 * 16 * 2


def _peak(**kw):
    return update_peak(SIZES, AXES, DTYPE, None, **kw)


def _built(count: int, output: int = PER_LAYER) -> int:
    """What building ``count`` eager layers holds at its worst moment.

    Two moments, and the peak is the larger. Computing one layer holds TWO
    source arrays, because dask holds the blocks it has computed and the
    concatenation of them at once, measured at 2.02 times the source. Interpolating
    one holds its source and its output. The layers already built sit beside
    either.
    """
    if not count:
        return 0
    computing = output * (count - 1) + 2 * PER_LAYER
    interpolating = output * count + PER_LAYER
    return max(computing, interpolating)


class TestItScalesWithEveryAxisOfTheSelection:
    @pytest.mark.parametrize("prepared", [0, 1, 2, 5, 40])
    def test_the_prepare_half_is_linear_in_the_layer_count(self, prepared) -> None:
        """Every channel is its own layer, so the layer count is an axis of its own."""
        prepare, _resident, _peak_bytes = _peak(prepared=prepared, prepared_positions=1)
        assert prepare == _built(prepared)

    @pytest.mark.parametrize("positions", [1, 2, 4, 10])
    def test_it_scales_with_positions(self, positions) -> None:
        """Every position is its own layer, so P multiplies the prepare half."""
        prepare, _r, _p = _peak(prepared=positions * 2, prepared_positions=positions)
        assert prepare == _built(positions * 2)

    @pytest.mark.parametrize("axis,size", [("T", 11), ("Z", 7)])
    def test_it_scales_with_the_axes_inside_one_layer(self, axis, size) -> None:
        """T and Z are inside a layer, so they scale the per-layer figure."""
        sizes = dict(SIZES, **{axis: size})
        prepare, _r, _p = update_peak(sizes, AXES, DTYPE, None, prepared=1, prepared_positions=1)
        per_layer = PER_LAYER // SIZES[axis] * size
        assert prepare == per_layer * 2, "the built layer and the source it was built from"

    def test_the_empty_case_is_zero_and_not_a_figure_for_nothing(self) -> None:
        """No layers built means no transient either, not one source array."""
        assert _peak(prepared=0, prepared_positions=0, resident_eager=0) == (0, 0, 0)


class TestTheTwoHalvesAddUp:
    def test_the_peak_is_the_sum_and_not_either_half(self) -> None:
        """Both copies are in memory at the same time.

        A pure removal is the other end of it: it frees memory and does not hold
        a second copy first, so the peak is the resident half alone.
        """
        prepare, resident, peak = _peak(prepared=2, prepared_positions=1, resident_eager=3)

        assert prepare == _built(2)
        assert resident == PER_LAYER * 3
        assert peak == prepare + resident, "an update reloading a group holds both copies"
        assert peak > PER_LAYER * 5, "and the one being built as well"

        no_prepare, still_resident, removal_peak = _peak(prepared=0, prepared_positions=0, resident_eager=3)

        assert no_prepare == 0
        assert still_resident == PER_LAYER * 3
        assert removal_peak == still_resident, "a pure removal holds nothing beyond what is resident"

    def test_a_lazy_target_prepares_a_graph_and_not_pixels(self) -> None:
        """The read still happens, at insertion, and still overlaps the old data.

        Compared against building four eager arrays rather than against one,
        because on this deliberately small stand-in one array is fifteen planes,
        the same order as two positions of reads plus what four layers keep. On
        the real files the ordinary one-position load is 239.5 MiB against a
        969.9 MiB array, where the sharper one-array claim holds.
        """
        _prepare_eager, _r, peak_eager = _peak(prepared=4, prepared_positions=2, resident_eager=4)
        prepare_lazy, resident_lazy, peak_lazy = _peak(
            prepared=4, prepared_positions=2, resident_eager=4, lazy_wanted=True
        )

        assert prepare_lazy < _built(4), "a lazy prepare is far below building four arrays"
        assert prepare_lazy > 0, "and it is not free either"
        assert resident_lazy == PER_LAYER * 4, "the old eager layers are still there"
        assert peak_lazy == prepare_lazy + resident_lazy < peak_eager

    def test_a_lazy_target_reads_per_position_and_keeps_per_layer(self) -> None:
        """The same two halves a lazy load has, for the same reasons.

        The same EIGHT layers are built either way, so spreading them over a
        second position costs one more read and nothing else.
        """
        one, _r, _p = _peak(prepared=8, prepared_positions=1, lazy_wanted=True)
        two, _r, _p = _peak(prepared=8, prepared_positions=2, lazy_wanted=True)
        plane, _stack, per_position = lazy_costs(SIZES, AXES, DTYPE, None, positions=1, channels=0)

        assert per_position == 0, "nothing ticked reads nothing, which is what makes the next line a read"
        one_read = plane * 2
        assert two - one == one_read, "a second position costs its own read and nothing else"
        assert two < 2 * one, "and not double, because the layers are the same layers"

    def test_a_lazy_update_is_charged_for_the_channels_it_builds(self) -> None:
        """The charge moves with the channels an update builds, not with the positions alone.

        Measured on the real ten-position file, one process per case: a COLD-cache
        update allocates 531.3 MiB and is charged 526.9 MiB, 1.008 times under. A
        charge of one channel however many are built reads 239.5 MiB, 2.22 times
        under, which is outside the 2x margin the half-of-free threshold gives itself.
        """
        one, _r, _p = _peak(prepared=1, prepared_positions=1, lazy_wanted=True)
        eight, _r, _p = _peak(prepared=8, prepared_positions=1, lazy_wanted=True)

        assert eight > one, "eight layers at one position cost more than one does"
        plane, _stack, _insert = lazy_costs(SIZES, AXES, DTYPE, None, positions=1, channels=1)
        kept_per_layer = eight - one
        assert kept_per_layer == 7 * (plane // int(SIZES["C"])) * 2 * 2, "seven more layers, each keeping its own"


class TestItRefusesToInventNumbers:
    def test_a_file_whose_axes_it_cannot_size_has_no_answer_rather_than_a_small_one(self) -> None:
        """Zero bytes is a number a caller acts on, and it means "this fits".

        Two ways to have no answer: no axes at all, or an axis missing from the
        sizes, where leaving it out of the product understates by exactly that axis.
        """
        assert update_peak({}, [], DTYPE, None, prepared=4, prepared_positions=1, resident_eager=4) is None
        assert update_peak({"Y": 8, "X": 8}, ["Z", "Y", "X"], DTYPE, None, prepared=1, prepared_positions=1) is None


class TestWhatShapeArithmeticCanCount:
    """The gaps a bound has to close to be a bound rather than a floor.

    The shape a resample will produce, the two source arrays one compute holds,
    scipy's float64 prefilter copy, and what is resident read off the layers.
    """

    def test_a_resample_is_counted_at_the_shape_it_will_produce(self) -> None:
        """The FILE's shape is the wrong one for something about to be zoomed.

        An upsample is decided by the interpolation moment, so the figure is
        written out literally beside the `_built` form: the two must not drift together.
        """
        raw = _peak(prepared=2, prepared_positions=1)
        zoomed = _peak(prepared=2, prepared_positions=1, output_shape=(10, 6, 16, 32))

        assert zoomed[0] > raw[0]
        big = 10 * 6 * 16 * 32 * 2
        assert zoomed[0] == _built(2, output=big), "two built layers beside one source"
        assert zoomed[0] == big * 2 + PER_LAYER

    def test_a_downsample_is_counted_at_two_sources_for_the_compute(self) -> None:
        """One compute holds the blocks and their concatenation at once.

        Counting one source per layer instead loses a whole source array at one
        layer, which runs 1.91 times under on a real file. At two layers the one
        already built sits beside the compute at its SMALLER shape, not the source's.
        """
        tiny = _peak(prepared=1, prepared_positions=1, output_shape=(1, 1, 2, 2))[0]

        assert tiny == 2 * PER_LAYER

        small = _peak(prepared=2, prepared_positions=1, output_shape=(1, 1, 4, 8))

        assert small[0] == _built(2, output=1 * 1 * 4 * 8 * 2)

    def test_a_spline_filter_above_order_one_is_counted(self) -> None:
        """scipy makes a float64 copy of what it filters, whatever the dtype.

        Only an eager prepare interpolates, so a lazy one pays no filter, and
        neither does a pure removal with a cubic interpolation selected, which
        reaches here as `prepared=0, prefilter=True`.
        """
        plain = _peak(prepared=2, prepared_positions=1)[0]
        filtered = _peak(prepared=2, prepared_positions=1, prefilter=True)[0]

        source_elements = PER_LAYER // DTYPE.itemsize
        assert filtered - plain == source_elements * 8

        assert _peak(prepared=4, prepared_positions=1, lazy_wanted=True, prefilter=True) == _peak(
            prepared=4, prepared_positions=1, lazy_wanted=True
        ), "nothing is interpolated, so nothing is filtered"
        assert _peak(prepared=0, prepared_positions=0, prefilter=True)[0] == 0

    def test_what_is_resident_can_be_read_off_the_layers_instead_of_guessed(self) -> None:
        """A resident layer was built at whatever resample was set then, so the file's shape cannot answer for it."""
        _prepare, resident, _peak_bytes = _peak(prepared=0, prepared_positions=0, resident_bytes=12345)

        assert resident == 12345
