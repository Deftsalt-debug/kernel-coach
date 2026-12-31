"""Record what every simulated CUDA thread does, while numba-cuda's CPU simulator runs the kernel.

Three hooks, none of which change the kernel's source:
  * arrays passed to the kernel are wrapped, so each element access logs a byte address;
  * `cuda.shared.array` and `cuda.atomic` are replaced by versions that log too;
  * `sys.monitoring` reports every source line, which gives the control flow.

A block is analysed and discarded as soon as it finishes, so memory use does not grow with the grid.
"""

import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np
from numba.cuda.simulator import kernel as _kernel
from numba.cuda.simulator import kernelapi as _api

from . import model
from .arch import WARP
from .simt import FlowGraph, replay

_TOOL = sys.monitoring.PROFILER_ID
_LINE = sys.monitoring.events.LINE
_atomic_lock = threading.Lock()


class _Lane(Protocol):
    """Numba block-thread fields plus the data installed by _init_thread."""

    _manager: "_Manager"
    thread_id: int
    kc_lines: list[int]
    kc_starts: list[int]
    kc_addresses: list[int]
    kc_keys: list[tuple]

    def syncthreads(self) -> None: ...


# Only use this in a simulated CUDA thread. Avoid a per-access wrapper in the trace hot path.
_thread = cast(Callable[[], _Lane], threading.current_thread)


@dataclass
class SiteStats:
    """Totals for one kind of access on one source line, e.g. "global load of x"."""

    line: int
    space: str  # "global" or "shared"
    op: str  # "load", "store" or "atomic"
    array: str
    size: int
    warp_instructions: int = 0
    lanes: int = 0
    requests: int = 0  # global: 32B requests. shared: passes over the banks.
    ideal: int = 0  # the fewest requests or passes the same data could have used


@dataclass
class KernelTrace:
    sites: dict[tuple, SiteStats] = field(default_factory=dict)
    warp_lines: int = 0  # source lines issued, counted once per warp
    lane_lines: int = 0  # the same, counted once per active lane
    divergent_warps: int = 0
    warps: int = 0
    blocks: int = 0


class _Array:
    """Array proxy that logs the byte address of each access."""

    def __init__(self, raw: np.ndarray, base: int, name: str, space: str, vector: int = 1):
        self.raw, self.base, self.name, self.space = raw, base, name, space
        self.vector = vector  # 4 when the last axis stands for a float4
        self.size = raw.itemsize * vector
        self.strides = raw.strides[:-1] if vector > 1 else raw.strides
        self.limits = raw.shape[:-1] if vector > 1 else raw.shape
        self.keys = {op: (space, op, name, self.size) for op in ("load", "store", "atomic")}

    def _log(self, index, op: str) -> None:
        idx = index if type(index) is tuple else (index,)
        offset = 0
        for i, stride, limit in zip(idx, self.strides, self.limits, strict=True):
            if not 0 <= i < limit:
                raise IndexError(f"{self.name}{index} is out of bounds for {self.limits}")
            offset += int(i) * stride
        t = _thread()
        t.kc_addresses.append(self.base + offset)
        t.kc_keys.append(self.keys[op])

    def __getitem__(self, index):
        self._log(index, "load")
        value = self.raw[index]
        return value.copy() if self.vector > 1 else value

    def __setitem__(self, index, value):
        self._log(index, "store")
        self.raw[index] = value


class _Shared:
    def __init__(self, tracer: "Tracer | None"):
        self._by_line: dict[int, object] = {}
        self._lock = threading.Lock()
        self._offset = 0
        self._tracer = tracer

    def array(self, shape, dtype):
        line = sys._getframe(1).f_lineno  # like the stock simulator: one allocation per source line
        with self._lock:
            if line not in self._by_line:
                raw = np.empty(shape, np.dtype(dtype))
                if self._tracer is None:
                    self._by_line[line] = raw
                else:
                    vector = 4 if raw.ndim == 3 else 1
                    self._by_line[line] = _Array(raw, self._offset, f"shared@{line}", "shared", vector)
                    self._offset += -(-raw.nbytes // 16) * 16
            return self._by_line[line]


class _Atomic(_api.FakeCUDAAtomic):
    def add(self, array, index, val):
        if not isinstance(array, _Array):
            return super().add(array, index, val)
        array._log(index, "atomic")
        with _atomic_lock:
            old = array.raw[index]
            array.raw[index] = old + val
        return old


class Module(_api.FakeCUDAModule):
    """The simulator's `cuda` module, plus warp shuffles, which numba-cuda 0.20.1 leaves out.

    A shuffle is emulated with a block-wide barrier on each side. That is stricter than hardware, but
    it returns the same values when whole warps shuffle together, as every kernel here does.
    """

    tracer: "Tracer | None" = None

    def __init__(self, grid_dim, block_dim, dynshared_size):
        super().__init__(grid_dim, block_dim, dynshared_size)
        self._atomic = _Atomic()
        self._slots: dict[int, object] = {}

    @property
    def shared(self):
        return _thread()._manager.kc_shared

    def _exchange(self, value, source_lane: int):
        me = _thread()
        self._slots[me.thread_id] = value
        me.syncthreads()
        got = self._slots[me.thread_id // WARP * WARP + source_lane]
        me.syncthreads()
        return got

    def shfl_down_sync(self, mask, value, delta):
        lane = self.laneid
        return self._exchange(value, lane + delta if lane + delta < WARP else lane)

    def shfl_xor_sync(self, mask, value, delta):
        return self._exchange(value, self.laneid ^ delta)


_stock_init = _kernel.BlockThread.__init__


def _init_thread(self: _Lane, f, manager, block, thread, debug) -> None:
    _stock_init(self, f, manager, block, thread, debug)
    self.kc_lines = []
    self.kc_starts = []  # how many accesses had been logged when each line began
    self.kc_addresses = []
    self.kc_keys = []
    if Module.tracer is not None:
        manager.kc_threads.append(self)


class _Manager(_kernel.BlockManager):
    """Runs a block exactly as the stock simulator does, then hands its threads to the tracer."""

    def run(self, grid_point, *args):
        tracer = Module.tracer
        self.kc_shared = _Shared(tracer)
        self.kc_threads: list[_Lane] = []
        try:
            super().run(grid_point, *args)
            if tracer is not None:
                self.kc_threads.sort(key=lambda t: t.thread_id)
                tracer._finish_block(self.kc_threads)
        finally:
            # Each lane points back to this manager. Release the block's trace immediately.
            self.kc_threads.clear()


_kernel.FakeCUDAModule = Module
_kernel.BlockManager = _Manager
_kernel.BlockThread.__init__ = _init_thread  # in place: the class names itself in super()


class Tracer:
    """Context manager. While active, every kernel launch is traced into `self.trace`."""

    def __init__(self, *functions):
        # Plain functions, or @cuda.jit kernels and helpers (whose Python source is `.fn`).
        self._codes = [getattr(f, "fn", f).__code__ for f in functions]
        self._next_base = 1 << 20
        self._graph = FlowGraph()
        self.trace = KernelTrace()

    def wrap(self, name: str, array: np.ndarray, vector: int = 1) -> _Array:
        base = self._next_base
        self._next_base += (array.nbytes + 255) // 256 * 256  # cudaMalloc aligns to 256 bytes
        return _Array(array, base, name, "global", vector)

    def __enter__(self):
        mon = sys.monitoring
        mon.use_tool_id(_TOOL, "warplens")
        mon.register_callback(_TOOL, _LINE, self._on_line)
        for code in self._codes:
            mon.set_local_events(_TOOL, code, _LINE)
        Module.tracer = self
        return self

    def __exit__(self, *exc):
        Module.tracer = None
        for code in self._codes:
            sys.monitoring.set_local_events(_TOOL, code, 0)
        sys.monitoring.register_callback(_TOOL, _LINE, None)
        sys.monitoring.free_tool_id(_TOOL)

    @staticmethod
    def _on_line(code, line):
        t = _thread()
        t.kc_lines.append(line)
        t.kc_starts.append(len(t.kc_addresses))

    # -- per-block analysis ------------------------------------------------------------------

    def _finish_block(self, threads: list[_Lane]) -> None:
        self.trace.blocks += 1
        for w in range(0, len(threads), WARP):
            self._finish_warp(threads[w : w + WARP])

    def _finish_warp(self, lanes: list[_Lane]) -> None:
        tr = self.trace
        tr.warps += 1
        head = lanes[0]
        if len(lanes) == WARP and all(t.kc_lines == head.kc_lines and t.kc_keys == head.kc_keys for t in lanes):
            # No divergence: the k-th access of every lane belongs to the same instruction.
            tr.warp_lines += len(head.kc_lines)
            tr.lane_lines += len(head.kc_lines) * WARP
            if head.kc_keys:
                matrix = np.array([t.kc_addresses for t in lanes], dtype=np.int64).T
                self._count(self._labels(head), matrix)
            return

        tr.divergent_warps += 1
        for t in lanes:
            if t.kc_lines:
                self._graph.add(t.kc_lines)
        labels, rows = [], []
        ends = [[*t.kc_starts[1:], len(t.kc_addresses)] for t in lanes]
        for active, positions in replay([t.kc_lines for t in lanes], self._graph):
            tr.warp_lines += 1
            tr.lane_lines += len(active)
            # Accesses made on this line: the k-th one in each lane is the same instruction.
            spans = [(i, lanes[i].kc_starts[p], ends[i][p]) for i, p in zip(active, positions, strict=True)]
            for k in range(max(e - s for _, s, e in spans)):
                groups: dict[tuple, list[int]] = {}
                for i, s, e in spans:
                    if s + k < e:
                        row = groups.setdefault(lanes[i].kc_keys[s + k], [model.INACTIVE] * WARP)
                        row[i] = lanes[i].kc_addresses[s + k]
                line = lanes[active[0]].kc_lines[positions[0]]
                for key, row in groups.items():
                    labels.append((line, k, *key))
                    rows.append(row)
        if rows:
            self._count(labels, np.array(rows, dtype=np.int64))

    @staticmethod
    def _labels(t: _Lane) -> list[tuple]:
        labels: list[tuple] = []
        for line, start, end in zip(t.kc_lines, t.kc_starts, [*t.kc_starts[1:], len(t.kc_keys)], strict=True):
            labels.extend((line, k, *t.kc_keys[start + k]) for k in range(end - start))
        return labels

    def _count(self, labels: list[tuple], matrix: np.ndarray) -> None:
        by_site: dict[tuple, list[int]] = {}
        for row, label in enumerate(labels):
            by_site.setdefault(label, []).append(row)
        for label, rows in by_site.items():
            line, _, space, op, array, size = label
            site = self.trace.sites.setdefault(label, SiteStats(line, space, op, array, size))
            m = matrix[rows]
            active = m >= 0
            if space == "shared":
                requests = model.shared_passes(m, size, atomic=op == "atomic")
                ideal = model.ideal_passes(m, size)
            else:
                requests = model.atomic_requests(m) if op == "atomic" else model.sectors(m, size)
                ideal = model.ideal_sectors(m, size)
            site.warp_instructions += len(rows)
            site.lanes += int(active.sum())
            site.requests += int(requests.sum())
            site.ideal += int(ideal.sum())
