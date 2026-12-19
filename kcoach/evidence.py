"""Domain checks shared by the CLI, cloud collector and offline report."""

import re
import sys

from .catalog import KERNELS

TAGS = {"metal": "MEASURED", "t4": "MEASURED", "sim": "SIMULATED", "lens": "MODELED"}


def header(data: dict, expected: str | None = None) -> None:
    if data.get("tag") not in TAGS.values() or (expected and data["tag"] != expected):
        raise ValueError(f"missing or unexpected result tag (expected {expected or 'a known tag'})")
    source = data.get("source")
    if not isinstance(source, str) or not source.strip() or not source.isprintable() or any(c in source for c in "|<>"):
        raise ValueError("expected a single-line source label")


def is_t4(name: object) -> bool:
    return isinstance(name, str) and re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", name.strip()) is not None


def count(data: dict, key: str, *, positive: bool = False) -> int:
    value = data.get(key)
    if type(value) is not int or value < int(positive):
        raise ValueError(f"invalid integer for {key}")
    return value


def number(data: dict, key: str, *, fraction: bool = False, positive: bool = False) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= sys.float_info.max:
        raise ValueError(f"expected a nonnegative finite value for {key}")
    if (positive and not value) or (fraction and value > 1):
        raise ValueError(f"out of range: {key}")
    return float(value)


def correctness(row: dict) -> None:
    if row.get("correct") is not True:
        raise ValueError("incorrect or missing reference result")
    number(row, "error_over_tolerance", fraction=True)


def timing(kernel: str, size: int, row: dict) -> None:
    count(row, "reps", positive=True)
    low, middle, high = (number(row, key, positive=True) for key in ("min_ms", "median_ms", "max_ms"))
    if not low <= middle <= high:
        raise ValueError("inconsistent timing range")
    flops = {"sgemm": 2 * size**3, "reduction": size, "softmax": 5 * size * 512}.get(kernel, 0)
    if number(row, "flops") != flops:
        raise ValueError("operation count does not match the problem size")


def ceilings(row: dict) -> None:
    for key in ("gflops", "triad_gbytes_per_s", "read_gbytes_per_s"):
        number(row, key, positive=True)
    count(row, "reps", positive=True)


def counters(row: dict, backend: str) -> None:
    count(row, "blocks", positive=True)
    number(row, "simd_efficiency", fraction=True)
    classes = row.get("classes")
    if not isinstance(classes, dict) or not classes:
        raise ValueError("missing memory classes")
    for access, values in classes.items():
        if not re.fullmatch(r"(?:global|shared) (?:atomic|load|store)", access) or not isinstance(values, dict):
            raise ValueError("invalid memory class")
        count(values, "requests")
        count(values, "warp_instructions", positive=True)
    if backend == "sim":
        for key in ("global_reads_past_l1", "global_writes_past_l1", "bank_conflict_cycles"):
            count(row, key)
        number(row, "ipc")
        number(row, "achieved_occupancy", fraction=True)
        for key in ("l1_hit_rate", "l2_hit_rate"):
            if key not in row or row[key] is not None:
                number(row, key, fraction=True)
        count(row, "cycles", positive=True)
        launches = row.get("kernel_cycles")
        if not isinstance(launches, list) or not launches or any(type(c) is not int or c < 1 for c in launches):
            raise ValueError("expected positive cycles for every launch")
        if len(launches) > row["blocks"] or sum(launches) != row["cycles"]:
            raise ValueError("inconsistent launch cycle counts")
    else:
        for key in ("bank_conflict_passes", "global_requests"):
            count(row, key)
        occupancy = row.get("occupancy")
        if not isinstance(occupancy, dict) or not occupancy:
            raise ValueError("missing occupancy")
        for limits in occupancy.values():
            if not isinstance(limits, dict):
                raise ValueError("invalid occupancy")
            number(limits, "fraction", fraction=True)
            number(limits, "grid_limited_fraction", fraction=True)
        sites = row.get("sites")
        if not isinstance(sites, list) or not sites:
            raise ValueError("missing trace sites")
        for site in sites:
            if not isinstance(site, dict) or site.get("space") not in ("global", "shared"):
                raise ValueError("invalid trace site")
            count(site, "size", positive=True)


def series(backend: str, kernel: str, data: dict, *, complete: bool) -> None:
    """A single run can be partial. Published comparisons must include the entire intended ladder."""
    if backend != "t4":
        header(data, TAGS[backend])
    size = count(data, "size", positive=True)
    KERNELS[kernel].check_size(size)
    names = [v.name for v in KERNELS[kernel].versions]
    expected = {names[0], names[-1]} if backend == "metal" else set(names)
    rows = data.get("versions")
    if not isinstance(rows, dict) or not rows or not rows.keys() <= expected or (complete and rows.keys() != expected):
        raise ValueError(f"{backend}/{kernel}: unexpected or missing versions")
    for name, row in rows.items():
        try:
            if not isinstance(row, dict):
                raise ValueError("expected a record")
            correctness(row)
            if backend in ("t4", "metal"):
                timing(kernel, size, row)
            else:
                counters(row, backend)
        except ValueError as e:
            raise ValueError(f"{backend}/{kernel}/{name}: {e}") from e
