"""Write cloud/kaggle_t4.ipynb. The notebook stays thin; the work is in cloud/run_t4.py."""

import json
import sys
from pathlib import Path

REPO = "https://github.com/Deftsalt-debug/kernel-coach.git"

INTRO = """\
# Kernel Coach on a T4

Builds every CUDA version for `sm_75`, checks it against a CPU reference, times it with CUDA events, tries
Nsight Compute, and writes `t4.json`.

Before you run it, in the right-hand panel under **Session options**:
1. **Accelerator**: GPU T4 x2
2. **Internet**: On

Then choose **Run All**. At the end, download `t4.json` from the **Output** panel."""

SETUP = f"""\
import os, pathlib, shutil, subprocess, tempfile

def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)

if not shutil.which("nvidia-smi"):
    raise SystemExit("Select GPU T4 x2 and run the notebook again.")
output = pathlib.Path("/kaggle/working/t4.json")
if output.exists():
    raise SystemExit("Download the existing t4.json and start a fresh session before running again.")
run("nvidia-smi", "-L")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Only the checkout created here is disposable. Leave any existing checkout alone.
workspace = tempfile.TemporaryDirectory(prefix="kernel-coach-")
repo = pathlib.Path(workspace.name) / "source"
run("git", "clone", "--depth", "1", "--single-branch", "--branch", "refurbish", "{REPO}", str(repo))
run("git", "rev-parse", "HEAD", cwd=repo)

if not shutil.which("nvcc") and not any(pathlib.Path("/usr/local").glob("cuda*/bin/nvcc")):
    run("apt-get", "update", "-qq")
    run("apt-get", "install", "-y", "-qq", "nvidia-cuda-toolkit")"""

RUN = """\
if output.exists():
    raise SystemExit("Keep the previous t4.json. Use a fresh session for a new run.")
run("python3", "cloud/run_t4.py", "--out", str(output), cwd=repo)"""

SHOW = """\
import json
data = json.loads(output.read_text())
print(data["tag"], "on", data["source"], "| CUDA", data["cuda"], "| counters:", data["profiling"])
for kernel, entry in data["kernels"].items():
    times = [row["median_ms"] for row in entry["versions"].values()]
    print(f"\\n{kernel} (size {entry['size']})")
    for name, row in entry["versions"].items():
        speedup, verdict = times[0] / row["median_ms"], "ok" if row["correct"] else "WRONG"
        print(f"  {name:28}{row['median_ms']:11.4f} ms {speedup:8.2f}x  {verdict}")
workspace.cleanup()"""


def cell(kind: str, source: str, index: int) -> dict:
    base: dict = {"cell_type": kind, "id": f"cell-{index}", "metadata": {}, "source": source.splitlines(keepends=True)}
    return base if kind == "markdown" else {**base, "execution_count": None, "outputs": []}


def notebook() -> dict:
    cells = [("markdown", INTRO), ("code", SETUP), ("code", RUN), ("code", SHOW)]
    return {
        "cells": [cell(k, s, i) for i, (k, s) in enumerate(cells)],
        "metadata": {
            "accelerator": "GPU",
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("kaggle_t4.ipynb")
    out.write_text(json.dumps(notebook(), indent=1) + "\n")
