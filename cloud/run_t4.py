#!/usr/bin/env python3
"""Build every version, run it on the NVIDIA GPU in this machine, and write results/t4.json.

Standard library only, so it runs on a bare Kaggle image. Timings are CUDA events. If Nsight Compute
is installed and allowed to read counters, a second, untimed pass adds hardware counters.
"""

import argparse
import csv
import datetime
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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
    return json.loads(m[1])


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
    if not values:
        raise RuntimeError("ncu printed no metrics")
    return {METRICS[k]: sum(v) if k.endswith(".sum") else sum(v) / len(v) for k, v in values.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/t4.json")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--size", type=int, help="override every problem size (for testing this script)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--any-gpu", action="store_true", help="accept a GPU that is not a T4 (for testing)")
    ap.add_argument("--build-flags", default="", help="extra nvcc flags")
    opt = ap.parse_args()

    nvcc = find("nvcc", "/usr/local/cuda/bin/nvcc", "/usr/local/cuda-*/bin/nvcc", "/opt/conda/bin/nvcc")
    if nvcc is None:
        sys.exit("nvcc was not found. The notebook's setup cell installs it.")
    os.environ["PATH"] = f"{Path(nvcc).parent}:{os.environ['PATH']}"
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    release = re.search(r"release ([\d.]+)", version)

    print(f"Building with {nvcc} (CUDA {release[1] if release else 'unknown'})", flush=True)
    build = ["bash", str(ROOT / "scripts/nvcc_build.sh"), str(BUILD), str(opt.jobs), *opt.build_flags.split()]
    subprocess.run(build, check=True)

    size = ["--size", str(opt.size)] if opt.size else []
    reps = ["--reps", str(opt.reps), *(["--warmup", "0"] if opt.any_gpu else [])]
    ceilings = execute(BUILD / "ceilings", *reps, *size)
    device = ceilings.pop("device")
    if "T4" not in device and not opt.any_gpu:
        sys.exit(f"This is a {device}, not a T4. In Kaggle choose Settings > Accelerator > GPU T4 x2.")
    print(f"Device: {device}", flush=True)

    ncu = find("ncu", "/usr/local/cuda*/bin/ncu", "/opt/nvidia/nsight-compute/*/ncu")
    profiling = "Nsight Compute" if ncu else "not available: ncu is not installed"
    kernels: dict[str, dict] = {}
    failures = []
    for source in sorted((ROOT / "kernels").glob("*/v*.cu")):
        kernel, name = source.parent.name, source.stem
        binary = BUILD / f"{kernel}__{name}"
        try:
            row = execute(binary, *reps, *size)
        except RuntimeError as e:
            failures.append(f"{kernel}/{name}")
            print(f"FAIL {kernel}/{name}: {e}", flush=True)
            continue
        if ncu and profiling == "Nsight Compute":
            try:
                row["counters"] = profile(ncu, binary, *size)
            except (RuntimeError, subprocess.TimeoutExpired, ValueError) as e:
                profiling = f"not available: {e}"
                print("Nsight Compute can't profile here, so this run keeps CUDA event timings only.")
                print(f"  {e}", flush=True)
        for key in ("kernel", "version", "device"):
            row.pop(key)
        entry = kernels.setdefault(kernel, {"size": row["size"], "versions": {}})
        row.pop("size")
        entry["versions"][name] = row
        print(f"ok   {kernel}/{name:26} {row['median_ms']:10.4f} ms", flush=True)

    data = {
        # Only a real T4 may produce a MEASURED file. Rehearsals on a simulator say so.
        "tag": "MEASURED" if "T4" in device else "REHEARSAL",
        "source": device,
        "cuda": release[1] if release else None,
        "gpu": gpu_details(),
        "date": datetime.date.today().isoformat(),
        "timer": "CUDA events, median",
        "profiling": profiling,
        "ceilings": ceilings,
        "kernels": kernels,
    }
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    opt.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"\nWrote {opt.out}" + (f"\nFAILED: {', '.join(failures)}" if failures else "\nEvery version passed."))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
