"""Warp Lens against cases small enough to work out by hand."""

import numpy as np
import pytest

from warplens import model
from warplens.arch import ARCHES

LANES = np.arange(32)
IDLE = model.INACTIVE


# -- coalescing ------------------------------------------------------------------------------------


def test_stride_1_floats_fill_four_sectors():
    # 32 lanes x 4 bytes = 128 bytes = 4 sectors of 32 bytes.
    assert model.sectors(4 * LANES) == [4]


def test_stride_32_floats_need_one_sector_per_lane():
    # Neighbouring lanes are 128 bytes apart, so no two share a sector.
    assert model.sectors(4 * 32 * LANES) == [32]


def test_misaligned_stride_1_spills_into_a_fifth_sector():
    # Bytes 16..143 touch sectors 0 to 4.
    assert model.sectors(16 + 4 * LANES) == [5]


def test_broadcast_and_bytes_and_float4():
    assert model.sectors(np.full(32, 64)) == [1]
    assert model.sectors(LANES, size=1) == [1]  # 32 bytes
    assert model.sectors(16 * LANES, size=16) == [16]  # 512 bytes


def test_inactive_lanes_cost_nothing():
    row = np.where(LANES < 8, 4 * LANES, IDLE)
    assert model.sectors(row) == [1]
    assert model.sectors(np.full(32, IDLE)) == [0]


def test_access_that_straddles_sectors_is_rejected():
    with pytest.raises(ValueError, match="aligned"):
        model.sectors(2 + 4 * LANES)


def test_ideal_counts_each_element_once():
    assert model.ideal_sectors(np.full(32, 64)) == [1]
    assert model.ideal_sectors(4 * 32 * LANES) == [4]


# -- global atomics --------------------------------------------------------------------------------


def test_atomics_on_one_word_cannot_share_a_request():
    assert model.atomic_requests(np.zeros(32, int)) == [32]


def test_atomics_on_distinct_words_coalesce_like_stores():
    assert model.atomic_requests(4 * LANES) == [4]


def test_atomic_sector_costs_its_most_contended_word():
    # Sector 0: word 0 three times and word 1 once -> 3. Sector 1: word 8 once -> 1.
    row = np.full(32, IDLE)
    row[:5] = [0, 0, 0, 4, 32]
    assert model.atomic_requests(row) == [4]


# -- shared-memory banks ---------------------------------------------------------------------------


def test_consecutive_words_use_every_bank_once():
    assert model.shared_passes(4 * LANES) == [1]


def test_transpose_column_walk_conflicts_32_ways():
    # tile[32][32]: lane k reads tile[k][5], word 32k + 5, and (32k + 5) % 32 is bank 5 for every lane.
    assert model.shared_passes(4 * (32 * LANES + 5)) == [32]


def test_padding_column_removes_the_transpose_conflict():
    # tile[32][33]: word 33k + 5, and (33k + 5) % 32 = (k + 5) % 32, which is different for every lane.
    assert model.shared_passes(4 * (33 * LANES + 5)) == [1]


def test_stride_2_conflicts_two_ways():
    assert model.shared_passes(4 * 2 * LANES) == [2]


def test_reading_one_word_is_a_broadcast_but_atomics_serialise():
    same = np.zeros(32, int)
    assert model.shared_passes(same) == [1]
    assert model.shared_passes(same, atomic=True) == [32]


def test_float4_needs_four_passes_even_when_perfectly_spread():
    # 32 lanes x 4 words = 128 words over 32 banks.
    assert model.shared_passes(16 * LANES, size=16) == [4]
    assert model.ideal_passes(16 * LANES, size=16) == [4]


# -- occupancy -------------------------------------------------------------------------------------


def test_occupancy_worked_by_hand_for_turing():
    # 256 threads = 8 warps. 52 registers round up to 56, so a block needs 56 * 256 = 14336 of 65536
    # registers and 4 fit. Shared memory: 65536 / 8192 = 8. Warp slots: 32 / 8 = 4.
    o = model.occupancy(ARCHES["sm_75"], 256, 52, 8192)
    assert o.limits == {"warps": 4, "blocks": 16, "registers": 4, "shared memory": 8}
    assert (o.blocks_per_sm, o.warps_per_sm, o.fraction) == (4, 32, 1.0)
    assert o.limited_by == ("warps", "registers")


def test_registers_can_halve_occupancy():
    # 65 registers round up to 72: 72 * 256 = 18432, and only 3 blocks fit. 3 * 8 / 32 = 75%.
    o = model.occupancy(ARCHES["sm_75"], 256, 65, 0)
    assert o.blocks_per_sm == 3
    assert o.fraction == 0.75
    assert o.limited_by == ("registers",)


def test_small_blocks_hit_the_block_limit():
    # One-warp blocks: 32 warp slots, but Turing holds only 16 blocks per SM.
    o = model.occupancy(ARCHES["sm_75"], 32, 8, 0)
    assert (o.blocks_per_sm, o.fraction, o.limited_by) == (16, 0.5, ("blocks",))


@pytest.mark.parametrize("size", [0, -1, 3, 64])
def test_sectors_require_a_real_aligned_access_width(size):
    with pytest.raises(ValueError, match="aligned"):
        model.sectors(4 * LANES, size)


def test_access_shape_and_resource_limits():
    with pytest.raises(ValueError, match="matrix"):
        model.sectors(np.zeros((1, 32, 2)))
    for threads, registers, shared in ((0, 0, 0), (-1, 0, 0), (32, -1, 0), (32, 1, -4)):
        with pytest.raises(ValueError, match="resource"):
            model.occupancy(ARCHES["sm_75"], threads, registers, shared)


def test_atomic_rows_are_independent_and_preserve_large_addresses():
    rows = np.full((3, 32), IDLE, dtype=np.int64)
    base = 2**55
    rows[0, :5] = [base, base + 4, base + 32, base + 32, -2]
    rows[2, :] = base
    np.testing.assert_array_equal(model.atomic_requests(rows), [3, 0, 32])
    assert model.atomic_requests(rows[:0]).shape == (0,)
