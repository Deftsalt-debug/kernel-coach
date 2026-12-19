"""numba-cuda ports of every .cu version, written line for line against the CUDA source.

Importing this package switches numba-cuda to its CPU simulator and installs Warp Lens' extensions
(warp shuffles and tracing). Each module exposes VERSIONS: version name -> launch(problem, wrap),
where `wrap(name, array, vector=1)` lets the tracer stand in for device memory.
"""

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

from ..problems import Problem

os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
os.environ["NUMBA_CUDA_USE_NVIDIA_BINDING"] = "0"  # no NVIDIA libraries on a Mac

from numba import cuda as cuda

import warplens.trace  # noqa: F401  (installs the simulator extensions)


@dataclass(frozen=True)
class Launch:
    """A port and the exact kernel/helper functions whose lines should be counted."""

    dispatch: Callable[[Problem, Callable], None]
    functions: tuple[Callable, ...]

    def __call__(self, problem: Problem, wrap: Callable) -> None:
        # The simulator polls barriers while holding the GIL. Keep this process-wide
        # tuning local to a launch and restore the caller's setting on failure too.
        previous = sys.getswitchinterval()
        try:
            sys.setswitchinterval(5e-5)
            self.dispatch(problem, wrap)
        finally:
            sys.setswitchinterval(previous)
