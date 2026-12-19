"""SIMULATED: run versions in GPGPU-Sim (inside Docker) and parse what it prints."""

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .. import evidence, results, storage
from ..catalog import KERNELS, ROOT

IMAGE = "kcoach-gpgpusim:c3eeb6d"
CONFIG = "SM75_RTX2060"
COMMIT = "c3eeb6d19016"

DOCKER_HELP = """\
Docker isn't available, and GPGPU-Sim only runs on Linux, so this step needs it.

Any one of these works:
  Docker Desktop   https://www.docker.com/products/docker-desktop/   then start the app
  OrbStack         brew install orbstack                             then start the app
  Colima           brew install colima docker && colima start --vm-type vz --vz-rosetta --cpu 6 --memory 8

Then run `make sim` again. You can still run make verify without Docker."""


def require_docker() -> None:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode:
        raise SystemExit(DOCKER_HELP)


def ensure_image() -> None:
    require_docker()
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
        print("Building the GPGPU-Sim image (a large download, then a compile)...")
        subprocess.run(["docker", "build", "--platform", "linux/amd64", "-t", IMAGE, str(ROOT / "sim")], check=True)


def container(raw: Path, *command: str) -> None:
    ensure_image()
    subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--platform", "linux/amd64",
         "-v", f"{ROOT}:/work:ro", "-v", f"{raw}:/out", "-w", "/work",
         "--entrypoint", "bash", IMAGE, *command], check=True)  # fmt: skip


def run(kernel: str, versions: list[str], jobs: int = 5, size: int | None = None) -> dict:
    if jobs < 1 or (size is not None and size < 1):
        raise ValueError("jobs and problem size must be positive")
    n = KERNELS[kernel].sim_size if size is None else size
    base = ROOT / "build" / ("sim-adhoc" if size is not None else "sim")
    base.mkdir(parents=True, exist_ok=True)
    raw = Path(tempfile.mkdtemp(prefix=f"{kernel}-", dir=base))
    print(f"Raw evidence in {raw.relative_to(ROOT)}", flush=True)
    container(raw, "sim/run.sh", "/out", str(jobs), *(f"{kernel}/{v}:{n}" for v in versions))
    return collect(kernel, versions, store=size is None, raw=raw)


def collect(kernel: str, versions: list[str], store: bool = True, raw: Path = ROOT / "build/sim") -> dict:
    parsed = {v: parse(raw / f"{kernel}__{v}") for v in versions}
    sizes = {p.pop("size") for p in parsed.values()}
    if len(sizes) != 1:
        raise ValueError(f"{kernel}: versions were simulated at different sizes: {sizes}")
    header = {"tag": "SIMULATED", "source": f"GPGPU-Sim {COMMIT}, config {CONFIG}", "size": sizes.pop()}
    if store and header["size"] != KERNELS[kernel].sim_size:
        raise ValueError(f"{kernel}: unexpected published size {header['size']}")
    if store:
        return results.update_versions("sim", kernel, header, parsed)
    return {**header, "versions": parsed}


def last(log: str, name: str) -> float:
    """Counters are cumulative and printed after each kernel, so the last value covers the whole run."""
    found = re.findall(rf"^[ \t]*{re.escape(name)}[ \t]*=[ \t]*([^\n]*)$", log, re.M)
    if not found:
        raise ValueError(f"GPGPU-Sim did not print {name}")
    text = found[-1].strip()
    if name == "gpu_tot_occupancy":
        text = text.removesuffix("%")
    try:
        value = float(text)
    except ValueError as e:
        raise ValueError(f"invalid {name}: {text!r}") from e
    if not math.isfinite(value) or value < 0 or (name != "gpu_tot_occupancy" and not value.is_integer()):
        raise ValueError(f"invalid {name}: {text!r}")
    return value


def warp_counts(log: str) -> dict[int, int]:
    """The final cumulative distribution must include all 32 active-lane buckets."""
    distributions = re.findall(r"^Stall:.*$", log, re.M)
    if not distributions:
        raise ValueError("missing warp distribution")
    counts = re.findall(r"\bW(\d+):(\d+)\b", distributions[-1])
    issued = {int(k): int(n) for k, n in counts}
    if len(counts) != 32 or set(issued) != set(range(1, 33)) or not sum(issued.values()):
        raise ValueError("invalid warp distribution")
    return issued


def parse(directory: Path) -> dict:
    status = storage.read(directory / "status.json")
    if status.get("exit") != 0:
        raise RuntimeError(f"simulation failed (exit {status.get('exit')}), see {directory}/run.log")
    if status.get("config") != CONFIG:
        raise ValueError(f"expected simulator configuration {CONFIG}")
    log = (directory / "run.log").read_text(errors="replace")
    host = re.findall(r"^KC_JSON (.*)$", log, re.M)
    if len(host) != 1:
        raise ValueError(f"expected one KC_JSON line in {directory}/run.log")
    app = storage.decode(host[0], "KC_JSON")
    if directory.name != f"{app.get('kernel')}__{app.get('version')}" or app.get("reps") != 1:
        raise ValueError(f"expected a single run of {directory.name}")
    evidence.correctness(app)
    issued = warp_counts(log)
    l1, l1_miss = last(log, "L1D_total_cache_accesses"), last(log, "L1D_total_cache_misses")
    l2, l2_miss = last(log, "L2_total_cache_accesses"), last(log, "L2_total_cache_misses")
    cycles, instructions = last(log, "gpu_tot_sim_cycle"), last(log, "gpu_tot_sim_insn")
    if cycles == 0 or l1_miss > l1 or l2_miss > l2:
        raise ValueError(f"inconsistent counters in {directory}")
    row = {
        "size": evidence.count(app, "size", positive=True),
        "correct": app["correct"],
        "error_over_tolerance": app["error_over_tolerance"],
        "cycles": int(cycles),
        "kernel_cycles": [int(c) for c in re.findall(r"^gpu_sim_cycle = (\d+)", log, re.M)],
        "instructions": int(instructions),
        "ipc": round(instructions / cycles, 4),
        "achieved_occupancy": last(log, "gpu_tot_occupancy") / 100,
        "blocks": int(last(log, "gpu_tot_issued_cta")),
        "warp_instructions": sum(issued.values()),
        "simd_efficiency": sum(k * n for k, n in issued.items()) / (32 * sum(issued.values())),
        "l1_accesses": int(l1),
        "l1_hit_rate": 1 - l1_miss / l1 if l1 else None,
        "l2_accesses": int(l2),
        "l2_hit_rate": 1 - l2_miss / l2 if l2 else None,
        "global_reads_past_l1": int(last(log, "gpgpu_n_mem_read_global")),
        "global_writes_past_l1": int(last(log, "gpgpu_n_mem_write_global")),
        "bank_conflict_cycles": int(last(log, "gpgpu_n_shmem_bkconflict")),
        "classes": classes(directory),
        "wall_seconds": evidence.count(status, "wall_seconds"),
    }
    evidence.counters(row, "sim")
    return row


_MEMORY_OP = re.compile(r"\b(ld|st|atom)(?:\.volatile)?\.(global|shared)\.")
_OPS = {"ld": "load", "st": "store", "atom": "atomic"}


def classes(directory: Path) -> dict:
    """Join gpgpu_inst_stats.txt (counters per PTX line) with the PTX, and total by kind of access.

    Columns come from ptx_file_line_stats_write_file() in src/cuda-sim/ptx-stats.cc. The counters are
    filled in by warp_inst_t::generate_mem_accesses() in src/abstract_hardware_model.cc: for shared
    memory the load on the busiest bank, for global memory the 32-byte requests before the L1.
    """
    ptx = {p.name: p.read_text().splitlines() for p in directory.glob("*.ptx")}
    out: dict[str, dict] = {}
    for row in (directory / "gpgpu_inst_stats.txt").read_text().splitlines()[1:]:
        where, values = row.split(" : ")
        name, line = where.rsplit(" ", 1)
        _, _, _, passes, shared_warps, requests, global_warps, *_ = (int(v) for v in values.split())
        if not (shared_warps or global_warps):
            continue
        if name not in ptx or not 1 <= int(line) <= len(ptx[name]):
            raise ValueError(f"{directory.name}: unknown PTX location {name}:{line}")
        op = _MEMORY_OP.search(ptx[name][int(line) - 1])
        if op is None:
            raise ValueError(f"{directory.name}: {name}:{line} has memory counters but no memory access")
        c = out.setdefault(f"{op[2]} {_OPS[op[1]]}", {"warp_instructions": 0, "requests": 0})
        c["warp_instructions"] += shared_warps + global_warps
        c["requests"] += passes + requests
    return dict(sorted(out.items()))
