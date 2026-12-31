"""The analytical model: pure functions from addresses and sizes to costs. No tracing in here.

A *warp access* is one memory instruction executed by one warp. It is a row of 32 byte addresses,
with INACTIVE in the lanes that did not take part. Every function accepts a matrix of such rows.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .arch import BANKS, SECTOR, WARP, WORD, Arch

INACTIVE = -1


def _rows(addresses) -> np.ndarray:
    a = np.atleast_2d(np.asarray(addresses, dtype=np.int64))
    if a.ndim != 2:
        raise ValueError("expected a lane vector or a matrix of warp accesses")
    if a.shape[1] != WARP:
        raise ValueError(f"a warp access has {WARP} lanes, got {a.shape[1]}")
    return a


def _distinct(values: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort each row and flag the first occurrence of every distinct active value."""
    filled = np.where(active, values, -1)
    s = np.sort(filled, axis=1)
    first = np.ones_like(s, dtype=bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    return s, first & (s >= 0)


def sectors(addresses, size: int = 4) -> np.ndarray:
    """Requests a load or store generates: the number of distinct 32-byte sectors the warp touches."""
    a = _rows(addresses)
    if size not in (1, 2, 4, 8, 16, SECTOR) or (a[a >= 0] % size).any():
        raise ValueError("accesses must be naturally aligned and fit in one sector")
    _, first = _distinct(a // SECTOR, a >= 0)
    return first.sum(axis=1)


def ideal_sectors(addresses, size: int = 4) -> np.ndarray:
    """Requests the same distinct elements would need if they were packed next to each other."""
    a = _rows(addresses)
    _, first = _distinct(a, a >= 0)
    return -(-first.sum(axis=1) * size // SECTOR)


def atomic_requests(addresses) -> np.ndarray:
    """Requests a global atomic generates.

    Lanes that hit the same word cannot share a request, because each needs its own
    read-modify-write. So a sector needs as many requests as its most contended word has lanes.
    """
    a = _rows(addresses)
    out = np.zeros(len(a), dtype=np.int64)
    for r, row in enumerate(a):
        # A row has just 32 addresses. Count them directly without sorting a new array.
        counts = Counter(row.tolist())
        worst: dict[int, int] = {}
        for word, n in counts.items():
            if word < 0:
                continue
            sector = word // SECTOR
            worst[sector] = max(worst.get(sector, 0), n)
        out[r] = sum(worst.values())
    return out


def shared_passes(addresses, size: int = 4, atomic: bool = False) -> np.ndarray:
    """Passes a shared-memory access needs: the load on its busiest bank.

    Each bank serves one 4-byte word per pass. Lanes reading the same word share the result, so only
    *distinct* words count. Atomics cannot share, so for them every lane counts.
    """
    a = _rows(addresses)
    words_per_lane = max(1, size // WORD)
    active = a >= 0
    w = (np.where(active, a, 0) // WORD)[:, :, None] + np.arange(words_per_lane)
    w = w.reshape(len(a), -1)
    act = np.repeat(active, words_per_lane, axis=1)
    s, counted = (w, act) if atomic else _distinct(w, act)
    load = np.zeros((len(a), BANKS), dtype=np.int64)
    rows = np.broadcast_to(np.arange(len(a))[:, None], s.shape)
    np.add.at(load, (rows[counted], s[counted] % BANKS), 1)
    return load.max(axis=1)


def ideal_passes(addresses, size: int = 4) -> np.ndarray:
    """Passes the same data would need if it were spread evenly over the banks."""
    a = _rows(addresses)
    words = max(1, size // WORD)
    _, first = _distinct(a, a >= 0)
    return -(-first.sum(axis=1) * words // BANKS)


@dataclass(frozen=True)
class Occupancy:
    blocks_per_sm: int  # how many blocks fit at once
    warps_per_sm: int
    fraction: float  # of the SM's warp slots
    limits: dict[str, int]  # blocks allowed by each resource on its own
    limited_by: tuple[str, ...]


def occupancy(arch: Arch, block_threads: int, registers: int, shared_bytes: int) -> Occupancy:
    """Theoretical occupancy: how many blocks fit in one SM before some resource runs out."""
    if block_threads <= 0 or registers < 0 or shared_bytes < 0:
        raise ValueError("expected positive block size and nonnegative resource counts")
    warps = -(-block_threads // WARP)
    regs = -(-registers // arch.register_unit) * arch.register_unit
    limits = {
        "warps": arch.max_warps // warps,
        "blocks": arch.max_blocks,
        "registers": arch.registers // (regs * warps * WARP) if regs else arch.max_blocks,
    }
    if shared_bytes:
        limits["shared memory"] = arch.shared_bytes // (-(-shared_bytes // arch.shared_unit) * arch.shared_unit)
    blocks = min(limits.values())
    return Occupancy(
        blocks_per_sm=blocks,
        warps_per_sm=blocks * warps,
        fraction=blocks * warps / arch.max_warps,
        limits=limits,
        limited_by=tuple(k for k, v in limits.items() if v == blocks),
    )
