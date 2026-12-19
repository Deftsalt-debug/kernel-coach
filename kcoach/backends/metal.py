"""MEASURED on this Mac: build the Swift host, run it, and store GPU-timestamped medians."""

import json
import platform
import shutil
import subprocess
import time

from .. import evidence, results, storage
from ..catalog import KERNELS, RESULTS, ROOT

BINARY = ROOT / "build/kcoach-metal"


def build() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("The Metal backend needs an Apple Silicon Mac.")
    if shutil.which("xcrun") is None:
        raise SystemExit("Swift is missing. Install the command line tools: xcode-select --install")
    source = ROOT / "metal/main.swift"
    if not BINARY.exists() or BINARY.stat().st_mtime < source.stat().st_mtime:
        BINARY.parent.mkdir(exist_ok=True)
        subprocess.run(["xcrun", "swiftc", "-O", "-o", str(BINARY), str(source)], check=True)


def chip() -> str:
    """For example "Apple M4 (10-core GPU, macOS 27.3)"."""
    command = ["system_profiler", "SPDisplaysDataType", "-json"]
    info = subprocess.run(command, capture_output=True, text=True, check=True)
    gpu = json.loads(info.stdout)["SPDisplaysDataType"][0]
    cores = f"{gpu['sppci_cores']}-core GPU, " if "sppci_cores" in gpu else ""
    return f"{gpu['sppci_model']} ({cores}macOS {platform.mac_ver()[0]})"


def busy_count(threshold: float = 50.0) -> int:
    """Other programs using more than `threshold` percent of one core.

    CPU and GPU share memory bandwidth on Apple Silicon, so a busy CPU slows memory-bound kernels down.
    """
    out = subprocess.run(["ps", "-Aro", "%cpu="], capture_output=True, text=True, check=True).stdout
    return sum(float(cpu) > threshold for cpu in out.split())


def wait_until_quiet(minutes: float = 20) -> None:
    """Require five quiet samples. Never write a process name into the published record."""
    deadline = time.monotonic() + 60 * minutes
    quiet_checks = 0
    while time.monotonic() < deadline:
        quiet_checks = 0 if busy_count() else quiet_checks + 1
        if quiet_checks == 5:
            return
        time.sleep(2)
    raise RuntimeError("Mac still busy. Retry the measurement under lighter load.")


def parse_run(text: str, kernels: list[str]) -> tuple[str, dict[str, dict]]:
    lines = text.splitlines()
    if not lines:
        raise ValueError("Metal host emitted no results")
    device = storage.decode(lines[0], "Metal").get("device")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("missing Metal device")
    batches: dict[str, dict] = {}
    for line in lines[1:]:
        row = storage.decode(line, "Metal")
        kernel = row.pop("kernel", None)
        if kernel not in kernels:
            raise ValueError(f"unexpected Metal kernel {kernel}")
        if kernel == "ceilings":
            if kernel in batches:
                raise ValueError("duplicate ceilings")
            evidence.ceilings(row)
            batches[kernel] = row
            continue
        size = evidence.count(row, "size", positive=True)
        version = row.pop("version", None)
        batch = batches.setdefault(kernel, {"size": size, "versions": {}})
        if batch["size"] != row.pop("size") or version in batch["versions"]:
            raise ValueError(f"inconsistent sizes or duplicate entries for {kernel}")
        batch["versions"][version] = row
    if batches.keys() != set(kernels):
        raise ValueError("incomplete Metal run")
    for kernel, batch in batches.items():
        if kernel != "ceilings":
            evidence.series("metal", kernel, {"source": device, "tag": "MEASURED", **batch}, complete=True)
    return device, batches


def run(kernels: list[str], small: bool = False) -> list[dict]:
    """A small correctness run never replaces timings."""
    build()
    kernels = kernels or [*KERNELS, "ceilings"]
    command = [str(BINARY), str(ROOT / "metal/shaders"), *(["--small"] if small else []), *kernels]
    if not small:
        wait_until_quiet()
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"Metal host failed: {process.stderr.strip()[-600:]}")
    device, batches = parse_run(process.stdout, kernels)
    if not small:
        source = chip()
        if not source.startswith(device + " ("):
            raise ValueError("Metal host and system profiler report different devices")
        if busy_count():
            raise RuntimeError("Mac became busy. Previous timings were preserved.")
        for kernel, batch in batches.items():
            rows = [batch] if kernel == "ceilings" else batch["versions"].values()
            for record in rows:
                record["busy_processes"] = []
            results.save(RESULTS / "metal" / f"{kernel}.json", {"tag": "MEASURED", "source": source, **batch})
    return [storage.decode(line, "Metal") for line in process.stdout.splitlines()[1:]]


def versions(kernel: str) -> list[str]:
    """Only the first and last versions of each ladder are ported."""
    all_versions = KERNELS[kernel].versions
    return [all_versions[0].name, all_versions[-1].name]
