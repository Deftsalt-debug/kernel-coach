#!/usr/bin/env python3
"""Build every version, run it on the NVIDIA GPU in this machine, and write results/t4.json.

Standard library only, so it runs on a bare Kaggle image. Timings are CUDA events. If Nsight Compute
is installed and allowed to read counters, a second, untimed pass adds hardware counters.
"""

import argparse
import csv
import datetime
import io
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# These modules only use the standard library and also run in the CUDA image.
from kcoach import evidence, storage
from kcoach.backends import t4
from kcoach.catalog import KERNELS, ROOT

BUILD = ROOT / "build/t4"

# Names checked with `ncu --query-metrics --chip tu104` (Nsight Compute 2022.3).
METRICS = {
    "sm__warps_active.avg.per_cycle_active": "warps_active_per_sm",
    "smsp__thread_inst_executed_per_inst_executed.ratio": "active_threads_per_warp_instruction",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "global_load_sectors",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum": "global_store_sectors",
    "l1tex__t_sector_hit_rate.pct": "l1_sector_hit_percent",
    "lts__t_sector_hit_rate.pct": "l2_sector_hit_percent",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum": "shared_bank_conflicts",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum": "shared_atomic_bank_conflicts",
    "dram__bytes.sum": "dram_bytes",
}


def find(tool: str, *places: str) -> str | None:
    if path := shutil.which(tool):
        return path
    for pattern in places:
        if found := sorted(Path("/").glob(pattern.lstrip("/"))):
            return str(found[-1])
    return None


def gpu_details() -> str | None:
    """Clocks, power limit and driver, so the timings can be put in context."""
    if not shutil.which("nvidia-smi"):
        return None
    query = "name,driver_version,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current"
    p = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True)
    return p.stdout.splitlines()[0] if p.returncode == 0 and p.stdout else None


def first_json(text: str) -> dict:
    m = re.search(r"^KC_JSON (.*)$", text, re.M)
    if not m:
        raise RuntimeError(f"no result line in the output:\n{text[-2000:]}")
    if len(re.findall(r"^KC_JSON ", text, re.M)) != 1:
        raise ValueError("expected one result per binary")
    return storage.decode(m[1], "KC_JSON")


def execute(binary: Path, *args: str) -> dict:
    p = subprocess.run([str(binary), *args], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{binary.name} failed with exit code {p.returncode}:\n{p.stderr[-2000:]}")
    return first_json(p.stdout)


def profile(ncu: str, binary: Path, *args: str) -> dict:
    """Counters summed (or averaged, for rates) over the version's kernels. Raises if not permitted."""
    command = [ncu, "--csv", "--metrics", ",".join(METRICS), str(binary), "--reps", "1", "--warmup", "0", *args]
    p = subprocess.run(command, capture_output=True, text=True, timeout=600)
    lines = p.stdout.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if p.returncode or start is None:
        message = [x for x in (p.stdout + p.stderr).splitlines() if x.startswith("==ERROR==")]
        raise RuntimeError(message[0] if message else "ncu printed no metrics")
    values: dict[str, list[float]] = {}
    for row in csv.DictReader(io.StringIO("\n".join(x for x in lines[start:] if x.startswith('"')))):
        if row.get("Metric Name") in METRICS:
            values.setdefault(row["Metric Name"], []).append(float(row["Metric Value"].replace(",", "")))
    if not values or not all(math.isfinite(n) for samples in values.values() for n in samples):
        raise RuntimeError("ncu did not return finite counters")
    return {METRICS[k]: sum(v) if k.endswith(".sum") else sum(v) / len(v) for k, v in values.items()}


def positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="results/t4.json by default, or a build file for rehearsals")
    ap.add_argument("--reps", type=positive, default=30)
    ap.add_argument("--size", type=positive, help="override every problem size (for testing this script)")
    ap.add_argument("--jobs", type=positive, default=os.cpu_count() or 2)
    ap.add_argument("--any-gpu", action="store_true", help="accept a GPU that is not a T4 (for testing)")
    ap.add_argument("--build-flags", default="", help="extra nvcc flags")
    opt = ap.parse_args(argv)
    rehearsal = opt.any_gpu or opt.size is not None
    target = opt.out or (ROOT / "build/t4-rehearsal/t4.json" if rehearsal else t4.PATH)
    if rehearsal and target.resolve() == t4.PATH.resolve():
        ap.error("rehearsals cannot replace results/t4.json")
    if rehearsal and target.exists():
        old = storage.read(target)
        if old.get("tag") != "REHEARSAL":
            ap.error("choose a new output file for this rehearsal")

    nvcc = find("nvcc", "/usr/local/cuda/bin/nvcc", "/usr/local/cuda-*/bin/nvcc", "/opt/conda/bin/nvcc")
    if nvcc is None:
        sys.exit("nvcc was not found. The notebook's setup cell installs it.")
    os.environ["PATH"] = f"{Path(nvcc).parent}:{os.environ['PATH']}"
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    release = re.search(r"release ([\d.]+)", version)

    print(f"Building with {nvcc} (CUDA {release[1] if release else 'unknown'})", flush=True)
    build = ["bash", str(ROOT / "scripts/nvcc_build.sh"), str(BUILD), str(opt.jobs), *shlex.split(opt.build_flags)]
    subprocess.run(build, check=True)

    size = ["--size", str(opt.size)] if opt.size else []
    reps = ["--reps", str(opt.reps), *(["--warmup", "0"] if opt.any_gpu else [])]
    ceilings = execute(BUILD / "ceilings", *reps, *size)
    device = ceilings.pop("device", None)
    if not isinstance(device, str) or ceilings.get("kernel") != "ceilings" or ceilings.get("reps") != opt.reps:
        raise ValueError("incorrect ceiling record")
    simulated = opt.any_gpu and device.startswith("GPGPU-Sim")
    if not simulated:
        evidence.ceilings(ceilings)
    if not evidence.is_t4(device) and not opt.any_gpu:
        sys.exit(f"This is a {device}, not a T4. In Kaggle choose Settings > Accelerator > GPU T4 x2.")
    print(f"Device: {device}", flush=True)

    ncu = find("ncu", "/usr/local/cuda*/bin/ncu", "/opt/nvidia/nsight-compute/*/ncu")
    profiling = "Nsight Compute" if ncu else "not available: ncu is not installed"
    kernels: dict[str, dict] = {}
    versions = [(k.name, v.name) for k in KERNELS.values() for v in k.versions]
    for kernel, name in versions:
        binary = BUILD / f"{kernel}__{name}"
        row = execute(binary, *reps, *size)
        if (row.get("kernel"), row.get("version"), row.get("device"), row.get("reps")) != (
            kernel,
            name,
            device,
            opt.reps,
        ):
            raise ValueError(f"{kernel}/{name}: inconsistent device, version or repetition count")
        actual_size = evidence.count(row, "size", positive=True)
        evidence.correctness(row)
        if simulated:
            for field in ("min_ms", "median_ms", "max_ms"):
                evidence.number(row, field)
                row.pop(field)
        else:
            evidence.timing(kernel, actual_size, row)
        if kernel in kernels and kernels[kernel]["size"] != actual_size:
            raise ValueError(f"{kernel}: versions ran at different problem sizes")
        if ncu and profiling == "Nsight Compute":
            try:
                row["counters"] = profile(ncu, binary, *size)
            except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as e:
                profiling = f"not available: {e}"
                print("Nsight Compute unavailable. Continuing without hardware counters.")
                print(f"  {e}", flush=True)
        for key in ("kernel", "version", "device"):
            row.pop(key)
        entry = kernels.setdefault(kernel, {"size": row["size"], "versions": {}})
        row.pop("size")
        entry["versions"][name] = row
        timing = "simulation only" if simulated else f"{row['median_ms']:10.4f} ms"
        print(f"ok   {kernel}/{name:26} {timing}", flush=True)

    data = {
        # Only a real T4 may produce a MEASURED file. Rehearsals on a simulator say so.
        "tag": "REHEARSAL" if rehearsal else "MEASURED",
        "source": device,
        "cuda": release[1] if release else None,
        "gpu": gpu_details(),
        "date": datetime.date.today().isoformat(),
        "timer": None if simulated else "CUDA events, median",
        "profiling": profiling,
        "ceilings": None if simulated else ceilings,
        "kernels": kernels,
    }
    if not rehearsal:
        t4.check(data)
    storage.write(target, storage.encode(data))
    print(f"\nWrote {target} ({data['tag']}). All {len(versions)} versions passed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"T4 run failed: {error}")
