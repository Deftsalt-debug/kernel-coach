"""numba-cuda ports of every .cu version, written line for line against the CUDA source.

Importing this package switches numba-cuda to its CPU simulator and installs Warp Lens' extensions
(warp shuffles and tracing). Each module exposes VERSIONS: version name -> launch(problem, wrap),
where `wrap(name, array, vector=1)` lets the tracer stand in for device memory.
"""

import os
import sys

os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
os.environ["NUMBA_CUDA_USE_NVIDIA_BINDING"] = "0"  # no NVIDIA libraries on a Mac

# The simulator's scheduler polls while holding the GIL. Switching threads more often makes
# barrier-heavy kernels about 8x faster and does not change their results.
sys.setswitchinterval(5e-5)

import warplens.trace  # noqa: E402, F401  (installs the simulator extensions)
