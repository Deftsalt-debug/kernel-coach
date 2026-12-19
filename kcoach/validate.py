"""Warp Lens (MODELED) against GPGPU-Sim (SIMULATED), version by version.

Both look at the same kernel at the same size, but share no code: Warp Lens traces the Python port,
GPGPU-Sim executes the PTX that nvcc produced from the .cu file. Every disagreement above 2% must
name a cause from CAUSES; tests/python/test_results.py enforces that.
"""

from . import results, storage
from .catalog import BUNDLED, KERNELS, RESULTS

PATH = RESULTS / "agreement.json"
THRESHOLD = 0.02

CAUSES = {
    "atomic-serialisation": "Warp Lens makes lanes that update the same shared word take turns. GPGPU-Sim "
    "counts distinct words per bank, as it does for loads, so same-bin collisions are free.",
    "wide-access": "A float4 access by a full warp needs several passes even when the banks are evenly loaded. "
    "Warp Lens only calls the passes beyond that minimum conflicts. GPGPU-Sim counts every pass after the first.",
    "no-cache-model": "Warp Lens counts requests as they leave the warp. GPGPU-Sim also has an L1 that "
    "absorbs repeated reads, so fewer requests travel on to the L2.",
    "line-weighting": "Warp Lens weighs each source line once. GPGPU-Sim weighs each PTX instruction, and "
    "the lines guarded by an `if` compile to several of them.",
    "slot-turnover": "Warp Lens assumes every slot that can be filled is filled. In GPGPU-Sim a warp that finishes "
    "early leaves its slot empty until its whole block is done, and the last blocks leave SMs partly empty.",
}


def _row(metric: str, lens: float, sim: float, cause: str | None, unit: str) -> dict:
    scale = max(abs(lens), abs(sim))
    difference = 0.0 if scale == 0 else (lens - sim) / scale
    agrees = abs(difference) <= THRESHOLD
    return {"metric": metric, "unit": unit, "lens": lens, "sim": sim, "difference": round(difference, 4),
            "agrees": agrees, "cause": None if agrees else cause}  # fmt: skip


def compare_version(lens: dict, sim: dict) -> list[dict]:
    rows = []
    has_wide = any(s["size"] > 4 and s["space"] == "shared" for s in lens["sites"])
    for name in sorted(set(lens["classes"]) | set(sim["classes"])):
        a = lens["classes"].get(name, {"warp_instructions": 0, "requests": 0})
        b = sim["classes"].get(name, {"warp_instructions": 0, "requests": 0})
        unit = "passes" if name.startswith("shared") else "requests"
        rows.append(_row(f"{name}: warp instructions", a["warp_instructions"], b["warp_instructions"], None, "count"))
        rate = [c["requests"] / c["warp_instructions"] if c["warp_instructions"] else 0 for c in (a, b)]
        cause = "atomic-serialisation" if name == "shared atomic" else None
        rows.append(_row(f"{name}: {unit} per instruction", rate[0], rate[1], cause, unit))
    conflict_cause = (
        "wide-access" if has_wide else "atomic-serialisation" if "shared atomic" in lens["classes"] else None
    )
    rows.append(
        _row(
            "bank-conflict passes",
            lens["bank_conflict_passes"],
            sim["bank_conflict_cycles"],
            conflict_cause,
            "passes",
        )
    )
    past_l1 = sim["global_reads_past_l1"] + sim["global_writes_past_l1"]
    rows.append(_row("global requests reaching the L2", lens["global_requests"], past_l1, "no-cache-model", "requests"))
    rows.append(_row("SIMD efficiency", lens["simd_efficiency"], sim["simd_efficiency"], "line-weighting", "fraction"))
    # Kernels of one version (softmax v1) are averaged; each covers a similar share of the run.
    occ = [o["grid_limited_fraction"] for o in lens["occupancy"].values()]
    rows.append(_row("occupancy", sum(occ) / len(occ), sim["achieved_occupancy"], "slot-turnover", "fraction"))
    return rows


def compare(lenses: dict[str, dict], simulations: dict[str, dict]) -> dict:
    """Compare complete, like-sized ladders without writing any derived files."""
    kernels: dict[str, dict] = {}
    for k in KERNELS.values():
        lens, sim = lenses[k.name], simulations[k.name]
        if lens["size"] != sim["size"]:
            raise ValueError(f"{k.name}: Warp Lens ran size {lens['size']} but GPGPU-Sim ran {sim['size']}")
        kernels[k.name] = {}
        for v in k.versions:
            rows = compare_version(lens["versions"][v.name], sim["versions"][v.name])
            for row in rows:
                if not row["agrees"] and row["cause"] not in CAUSES:
                    raise ValueError(f"{k.name}/{v.name}: unexplained disagreement in {row['metric']}")
            kernels[k.name][v.name] = rows
    return {
        "tags": {"lens": "MODELED", "sim": "SIMULATED"},
        "sources": {"lens": lenses["reduction"]["source"], "sim": simulations["reduction"]["source"]},
        "threshold": THRESHOLD,
        "causes": CAUSES,
        "kernels": kernels,
    }


def build() -> dict:
    data = compare(results.ladder_set("lens"), results.ladder_set("sim"))
    if not BUNDLED:
        storage.write(PATH, storage.encode(data))
    return data


def summary(data: dict) -> dict[str, tuple[int, int]]:
    """Metric family -> (rows that agree, rows compared)."""
    tally: dict[str, list[int]] = {}
    for versions in data["kernels"].values():
        for rows in versions.values():
            for r in rows:
                family = r["metric"].split(": ")[-1]
                family = "requests or passes per instruction" if "per instruction" in family else family
                t = tally.setdefault(family, [0, 0])
                t[0] += r["agrees"]
                t[1] += 1
    return {k: (a, n) for k, (a, n) in tally.items()}
