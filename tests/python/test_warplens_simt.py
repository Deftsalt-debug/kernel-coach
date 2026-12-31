"""SIMT replay and end-to-end tracing on kernels whose warp behaviour is known."""

import numpy as np

from kcoach.ports import cuda
from warplens.simt import FlowGraph, replay
from warplens.trace import Tracer


def issue(histories):
    graph = FlowGraph()
    for h in histories:
        graph.add(h)
    return [(histories[lanes[0]][pos[0]], lanes) for lanes, pos in replay(histories, graph)]


def test_if_else_serialises_then_rejoins():
    # Line 1 branches: lanes 0 and 1 take line 2, lane 2 takes line 3, and all meet at line 4.
    steps = issue([[1, 2, 4], [1, 2, 4], [1, 3, 4]])
    assert steps == [(1, [0, 1, 2]), (3, [2]), (2, [0, 1]), (4, [0, 1, 2])]


def test_lanes_that_skip_an_if_wait_inside_the_loop():
    # A loop (line 1) whose body (line 2) holds an if (line 3). Pairing lanes by "k-th time on this
    # line" would mix iterations here; the post-dominator keeps them aligned.
    a = [1, 2, 3, 1, 2, 1, 9]  # takes the if in iteration 0
    b = [1, 2, 1, 2, 3, 1, 9]  # takes it in iteration 1
    steps = issue([a, b])
    assert steps == [
        (1, [0, 1]),
        (2, [0, 1]),
        (3, [0]),
        (1, [0, 1]),
        (2, [0, 1]),
        (3, [1]),
        (1, [0, 1]),
        (9, [0, 1]),
    ]


def test_early_loop_exit_waits_at_the_end():
    steps = issue([[1, 2, 1, 9], [1, 2, 1, 2, 1, 9]])
    assert steps[-1] == (9, [0, 1])
    assert (2, [1]) in steps


@cuda.jit
def strided(x, out, stride):
    t = cuda.threadIdx.x
    out[t] = x[t * stride]


@cuda.jit
def half_warp(out):
    t = cuda.threadIdx.x
    if t % 2 == 0:
        out[t] = 1
    out[t + 32] = 2


def sites(trace):
    return {(s.op, s.array): s for s in trace.sites.values()}


def test_tracing_counts_coalesced_and_strided_loads():
    for stride, requests in ((1, 4), (32, 32)):
        x, out = np.arange(1024, dtype=np.float32), np.zeros(32, np.float32)
        tracer = Tracer(strided)
        with tracer:
            strided[1, 32](tracer.wrap("x", x), tracer.wrap("out", out), stride)
        assert out.tolist() == x[::stride][:32].tolist()
        s = sites(tracer.trace)
        assert s["load", "x"].requests == requests
        assert s["store", "out"].requests == 4


def test_tracing_measures_divergence():
    out = np.zeros(64, np.float32)
    tracer = Tracer(half_warp)
    with tracer:
        half_warp[1, 32](tracer.wrap("out", out))
    t = tracer.trace
    assert t.divergent_warps == 1
    # Four lines are issued: t, if, the guarded store with 16 lanes, and the last store.
    assert (t.warp_lines, t.lane_lines) == (4, 3 * 32 + 16)


def test_completed_blocks_release_their_lane_histories(monkeypatch):
    tracer = Tracer(strided)
    finish = tracer._finish_block
    managers = []

    def record(threads):
        managers.append(threads[0]._manager)
        finish(threads)

    monkeypatch.setattr(tracer, "_finish_block", record)
    x, out = np.arange(32, dtype=np.float32), np.zeros(32, np.float32)
    with tracer:
        strided[2, 32](tracer.wrap("x", x), tracer.wrap("out", out), 1)
    assert len(managers) == tracer.trace.blocks == 2
    assert all(not manager.kc_threads for manager in managers)
    assert sites(tracer.trace)["load", "x"].lanes == 64
