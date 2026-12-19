"""MEASURED on this Mac: build the Swift host, run it, and store GPU-timestamped medians."""

import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

from .. import results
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


def busy_processes(threshold: float = 50.0) -> list[str]:
    """Other programs using more than `threshold` percent of one core.

    CPU and GPU share memory bandwidth on Apple Silicon, so a busy CPU slows memory-bound kernels down.
    """
    out = subprocess.run(["ps", "-Aro", "%cpu=,comm="], capture_output=True, text=True, check=True).stdout
    rows = (line.split(None, 1) for line in out.splitlines())
    return [f"{Path(name).name} ({cpu}%)" for cpu, name in rows if float(cpu) > threshold]


def wait_until_quiet(minutes: float = 20) -> list[str]:
    """Wait for background work such as a malware scan to end. Returns whatever is still busy."""
    deadline = time.monotonic() + 60 * minutes
    quiet_checks = 0
    while True:
        busy = busy_processes()
        quiet_checks = 0 if busy else quiet_checks + 1
        if quiet_checks == 5:  # five checks in a row, two seconds apart
            return []
        if busy and time.monotonic() > deadline:
            print(f"Timing anyway, although these are busy: {', '.join(busy)}")
            return busy
        time.sleep(2)


def run(kernels: list[str], small: bool = False) -> list[dict]:
    """Run the host. `small` is a fast correctness pass whose timings mean nothing, so it isn't stored."""
    build()
    command = [str(BINARY), str(ROOT / "metal/shaders"), *(["--small"] if small else []), *kernels]
    before = [] if small else wait_until_quiet()
    out = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    busy = sorted({*before, *([] if small else busy_processes())})
    rows = [json.loads(line) for line in out.splitlines()][1:]  # the first line names the device
    if small:
        return rows
    device = chip()
    for row in rows:
        row["busy_processes"] = busy  # empty means the Mac was quiet before and after
        kernel = row.pop("kernel")
        header = {"tag": "MEASURED", "source": device}
        if kernel == "ceilings":
            results.save(RESULTS / "metal/ceilings.json", {**header, **row})
        else:
            version = row.pop("version")
            header["size"] = row.pop("size")
            results.update_versions("metal", kernel, header, {version: row})
    return rows


def versions(kernel: str) -> list[str]:
    """Only the naive and the best version of each ladder are ported."""
    all_versions = KERNELS[kernel].versions
    return [all_versions[0].name, all_versions[-1].name]
