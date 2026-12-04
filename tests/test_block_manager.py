import random

import pytest

from minillm.kv.block_manager import BlockManager, OutOfBlocks


def test_allocate_free_roundtrip():
    bm = BlockManager(num_blocks=4, block_size=16)
    a, b = bm.allocate(), bm.allocate()
    assert a != b and bm.num_free == 2 and bm.num_used == 2
    bm.decref(a)
    bm.decref(b)
    assert bm.num_free == 4 and bm.ref_counts == [0, 0, 0, 0]


def test_refcount_shares_block_until_last_owner_frees():
    bm = BlockManager(2, 16)
    blk = bm.allocate()
    bm.incref(blk)
    bm.decref(blk)
    assert bm.num_free == 1  # still owned once
    bm.decref(blk)
    assert bm.num_free == 2


def test_double_free_and_incref_of_free_block_are_errors():
    bm = BlockManager(2, 16)
    blk = bm.allocate()
    bm.decref(blk)
    with pytest.raises(AssertionError):
        bm.decref(blk)
    with pytest.raises(AssertionError):
        bm.incref(blk)


@pytest.mark.parametrize(
    ("tokens", "blocks"), [(0, 0), (1, 1), (15, 1), (16, 1), (17, 2), (32, 2), (33, 3)]
)
def test_blocks_needed_edges(tokens, blocks):
    assert BlockManager(8, 16).blocks_needed(tokens) == blocks


def test_grow_appends_only_when_crossing_block_boundary():
    bm = BlockManager(8, 16)
    table: list[int] = []
    bm.grow(table, 0)  # empty sequence needs no block
    assert table == []
    bm.grow(table, 16)  # exactly one full block
    assert len(table) == 1
    for n in range(17, 33):  # decode appends inside block 2: one allocation total
        bm.grow(table, n)
    assert len(table) == 2 and bm.num_used == 2
    bm.grow(table, 10)  # shrinking request is a no-op
    assert len(table) == 2


def test_out_of_blocks_is_all_or_nothing():
    bm = BlockManager(3, 16)
    t1: list[int] = []
    bm.grow(t1, 32)  # 2 blocks
    t2: list[int] = []
    assert not bm.can_grow(t2, 33)  # needs 3, only 1 free
    with pytest.raises(OutOfBlocks):
        bm.grow(t2, 33)
    assert t2 == [] and bm.num_free == 1  # nothing was partially allocated
    bm.grow(t2, 16)
    with pytest.raises(OutOfBlocks):
        bm.allocate()


def test_full_pool_then_free_everything():
    bm = BlockManager(5, 4)
    tables = [[] for _ in range(5)]
    for t in tables:
        bm.grow(t, 4)
    assert bm.num_free == 0
    for t in tables:
        bm.free_table(t)
    assert bm.num_free == 5 and all(t == [] for t in tables)


def test_fragmentation_noncontiguous_blocks_are_fully_usable():
    """Free every other sequence; a new long sequence must fit in the scattered holes."""
    bm = BlockManager(num_blocks=10, block_size=4)
    tables = [[] for _ in range(10)]
    for t in tables:
        bm.grow(t, 4)
    for t in tables[::2]:
        bm.free_table(t)
    free_blocks = {i for i in range(10) if bm.ref_counts[i] == 0}
    assert free_blocks == {0, 2, 4, 6, 8}  # no two free blocks are adjacent
    big: list[int] = []
    bm.grow(big, 20)  # needs 5 blocks: all the holes
    assert sorted(big) == [0, 2, 4, 6, 8] and bm.num_free == 0
    assert bm.slot(big, 0)[0] == big[0] and bm.slot(big, 19) == (big[4], 3)


def test_random_alloc_free_never_leaks():
    rng = random.Random(0)
    bm = BlockManager(64, 8)
    live: list[list[int]] = []
    for _ in range(2000):
        if live and rng.random() < 0.4:
            bm.free_table(live.pop(rng.randrange(len(live))))
        else:
            t: list[int] = []
            n = rng.randint(0, 40)
            if bm.can_grow(t, n):
                bm.grow(t, n)
                live.append(t)
        held = sum(len(t) for t in live)
        assert bm.num_used == held
        assert all(c in (0, 1) for c in bm.ref_counts)
    for t in live:
        bm.free_table(t)
    assert bm.num_free == 64


def test_utilization():
    bm = BlockManager(8, 16)
    t: list[int] = []
    bm.grow(t, 17)
    assert bm.utilization(17) == 17 / 32
