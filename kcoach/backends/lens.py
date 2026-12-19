"""MODELED: trace the numba-cuda port of a version and run Warp Lens over it."""

import importlib
from dataclasses import asdict

from warplens import model
from warplens.arch import ARCHES

from .. import problems, results
from ..catalog import KERNELS
from . import ptxas

ARCH = "sm_75"
SIM_SMS = 30  # SMs in GPGPU-Sim's SM75_RTX2060 config, used only to model a partly filled GPU


def run(kernel: str, version: str, size: int | None = None, *, store: bool = True) -> dict:
    from ..ports import __name__ as ports  # importing this switches numba to its simulator

    launch = importlib.import_module(f"{ports}.{kernel}").VERSIONS[version]
    from warplens.trace import Tracer

    if size is not None and size <= 0:
        raise ValueError("problem size must be positive")
    problem = getattr(problems, kernel)(size if size is not None else KERNELS[kernel].sim_size)
    tracer = Tracer(*launch.functions)
    with tracer:
        launch(problem, tracer.wrap)
    error = problem.error_over_tolerance()
    if error > 1:
        raise AssertionError(f"{kernel}/{version}: traced port is wrong ({error:.2f}x tolerance)")

    t = tracer.trace
    classes: dict[str, dict[str, int]] = {}
    for site in t.sites.values():
        c = classes.setdefault(f"{site.space} {site.op}", {"warp_instructions": 0, "requests": 0, "ideal": 0})
        for key in c:
            c[key] += getattr(site, key)
    glob = [c for name, c in classes.items() if name.startswith("global")]
    shared = [c for name, c in classes.items() if name.startswith("shared")]

    warps_per_block = t.warps // t.blocks
    resources = ptxas.load()[f"{kernel}/{version}"]
    launches = len(resources)
    occupancy = {}
    for name, use in resources.items():
        o = model.occupancy(ARCHES[ARCH], warps_per_block * 32, use["registers"], use["shared_bytes"])
        # With a small grid, the average busy SM holds fewer blocks than it has room for.
        grid = t.blocks // launches
        resident = min(o.blocks_per_sm, grid / min(grid, SIM_SMS))
        occupancy[name] = {
            **asdict(o),
            **use,
            "grid_limited_fraction": resident * warps_per_block / ARCHES[ARCH].max_warps,
        }

    record = {
        "correct": True,
        "error_over_tolerance": error,
        "blocks": t.blocks,
        "warps": t.warps,
        "global_requests": sum(c["requests"] for c in glob),
        "global_ideal_requests": sum(c["ideal"] for c in glob),
        "global_bytes": sum(c["requests"] for c in glob) * 32,
        "bank_conflict_passes": sum(c["requests"] - c["ideal"] for c in shared),
        "simd_efficiency": t.lane_lines / (32 * t.warp_lines),
        "divergent_warps": t.divergent_warps,
        "occupancy": occupancy,
        "classes": dict(sorted(classes.items())),
        "sites": [asdict(s) for s in sorted(t.sites.values(), key=lambda s: s.line)],
    }
    header = {"tag": "MODELED", "source": f"Warp Lens, {ARCH}", "size": problem.size}
    if store and size is None:  # ad-hoc sizes are for exploration and are never stored
        results.update_versions("lens", kernel, header, {version: record})
    return {**header, **record}
