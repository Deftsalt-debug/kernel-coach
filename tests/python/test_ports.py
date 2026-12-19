"""Every numba-cuda port must match the double-precision reference under the CUDA simulator."""

import pytest

from kcoach import problems
from kcoach.ports import histogram, reduction, sgemm, softmax, transpose

PORTS = {
    "reduction": reduction,
    "transpose": transpose,
    "sgemm": sgemm,
    "softmax": softmax,
    "histogram": histogram,
}
# The awkward sizes make the last block partly empty.
SIZES = {"reduction": [1, 5000], "transpose": [64], "sgemm": [64], "softmax": [16], "histogram": [1, 5000]}

CASES = [(k, v, n) for k, mod in PORTS.items() for v in mod.VERSIONS for n in SIZES[k]]


@pytest.mark.parametrize(("kernel", "version", "size"), CASES)
def test_port_matches_reference(kernel, version, size):
    p = getattr(problems, kernel)(size)
    PORTS[kernel].VERSIONS[version](p, lambda name, array, vector=1: array)
    assert p.error_over_tolerance() <= 1.0


def test_launch_restores_scheduler_after_an_error():
    import sys

    from kcoach.ports import Launch

    previous = sys.getswitchinterval()

    def fail(problem, wrap):
        assert sys.getswitchinterval() == pytest.approx(5e-5, abs=1e-6)
        raise ValueError("bad sample")

    with pytest.raises(ValueError, match="bad sample"):
        Launch(fail, ())(problems.reduction(1), lambda *args: None)
    assert sys.getswitchinterval() == pytest.approx(previous, abs=1e-6)
