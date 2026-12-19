"""Registers and shared memory per kernel, as ptxas reports them at compile time."""

import json
import re

from ..catalog import KERNELS, RESULTS, ROOT

PATH = RESULTS / "ptxas.json"
_ENTRY = re.compile(r"Function properties for (\S+).*?Used (\d+) registers(?:, (\d+) bytes smem)?", re.S)


def collect(build_dir=ROOT / "build/nvcc") -> dict:
    """Parse the reports scripts/nvcc_build.sh leaves behind into results/ptxas.json."""
    versions = {}
    for kernel in KERNELS.values():
        for v in kernel.versions:
            text = (build_dir / f"{kernel.name}__{v.name}.ptxas.txt").read_text()
            entries = {
                demangle(m[1]): {"registers": int(m[2]), "shared_bytes": int(m[3] or 0)} for m in _ENTRY.finditer(text)
            }
            if not entries:
                raise ValueError(f"no ptxas report for {kernel.name}/{v.name}")
            versions[f"{kernel.name}/{v.name}"] = entries
    data = {"source": "ptxas, CUDA 11.8, -arch=sm_75 -O3 (compile-time inputs to MODELED occupancy)",
            "versions": versions}  # fmt: skip
    PATH.write_text(json.dumps(data, indent=1) + "\n")
    return data


def demangle(symbol: str) -> str:
    """_Z7row_maxPKfPf -> row_max. Only plain functions are needed."""
    m = re.match(r"_Z(\d+)", symbol)
    return symbol[m.end() : m.end() + int(m[1])] if m else symbol


def load() -> dict:
    return json.loads(PATH.read_text())["versions"]
