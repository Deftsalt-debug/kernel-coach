"""Inputs, references and tolerances, identical to the C++ hosts in kernels/*/host.h."""

from dataclasses import dataclass, field

import numpy as np

UNIT_ROUNDOFF = 2.0**-24
COLS = 512  # softmax row length, as in kernels/softmax/host.h
BINS = 256


def mix32(count: int, seed: int) -> np.ndarray:
    """kc::mix32 for i in [0, count)."""
    with np.errstate(over="ignore"):
        h = np.arange(count, dtype=np.uint32) + np.uint32((seed * 0x9E3779B9) & 0xFFFFFFFF)
        h ^= h >> np.uint32(16)
        h *= np.uint32(0x85EBCA6B)
        h ^= h >> np.uint32(13)
        h *= np.uint32(0xC2B2AE35)
        h ^= h >> np.uint32(16)
    return h


def unit_float(count: int, seed: int) -> np.ndarray:
    return (mix32(count, seed) >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)


@dataclass
class Problem:
    size: int
    inputs: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    want: np.ndarray
    tolerance: np.ndarray | float  # absolute, per element; 0 means exact
    scratch: dict[str, np.ndarray] = field(default_factory=dict)

    def error_over_tolerance(self) -> float:
        """Worst error as a fraction of its tolerance. At most 1 passes; NaN becomes infinity."""
        got = next(iter(self.outputs.values())).reshape(self.want.shape).astype(np.float64)
        err = np.abs(got - self.want)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(err == 0, 0.0, err / self.tolerance)
        return float(np.nan_to_num(ratio, nan=np.inf).max())


def reduction(n: int) -> Problem:
    x = unit_float(n, 1)
    wide = x.astype(np.float64)
    tol = 4 * np.sqrt(n) * UNIT_ROUNDOFF * np.abs(wide).sum()
    return Problem(n, {"x": x}, {"out": np.zeros(1, np.float32)}, np.array([wide.sum()]), tol)


def transpose(n: int) -> Problem:
    n = -(-n // 32) * 32
    m = unit_float(n * n, 2)
    want = m.reshape(n, n).T.astype(np.float64)
    return Problem(n, {"in": m}, {"out": np.zeros(n * n, np.float32)}, want, 0.0)


def sgemm(n: int) -> Problem:
    n = -(-n // 64) * 64
    a = unit_float(n * n, 31) - np.float32(0.5)
    b = unit_float(n * n, 32) - np.float32(0.5)
    wa, wb = a.reshape(n, n).astype(np.float64), b.reshape(n, n).astype(np.float64)
    # Accelerate's matmul raises spurious floating-point flags on Apple Silicon; the inputs are finite.
    with np.errstate(all="ignore"):
        want, scale = wa @ wb, np.abs(wa) @ np.abs(wb)
    tol = 4 * np.sqrt(n) * UNIT_ROUNDOFF * scale
    return Problem(n, {"A": a, "B": b}, {"C": np.zeros(n * n, np.float32)}, want, tol)


def softmax(rows: int) -> Problem:
    rows = -(-rows // 8) * 8
    x = np.float32(16) * unit_float(rows * COLS, 4) - np.float32(8)
    wide = x.reshape(rows, COLS).astype(np.float64)
    top = wide.max(axis=1, keepdims=True)
    e = np.exp(wide - top)
    want = e / e.sum(axis=1, keepdims=True)
    rel = 8 * UNIT_ROUNDOFF * ((top - wide.min(axis=1, keepdims=True)) + np.sqrt(COLS))
    scratch = {"max": np.zeros(rows, np.float32), "sum": np.zeros(rows, np.float32)}
    return Problem(rows, {"x": x}, {"y": np.zeros(rows * COLS, np.float32)}, want, rel * want, scratch)


def histogram(n: int) -> Problem:
    r = mix32(n, 5)
    x = (((r & 0xFF) + ((r >> np.uint32(8)) & 0xFF)) >> np.uint32(1)).astype(np.uint8)
    want = np.bincount(x, minlength=BINS).astype(np.float64)
    return Problem(n, {"x": x}, {"hist": np.zeros(BINS, np.uint32)}, want, 0.0)
