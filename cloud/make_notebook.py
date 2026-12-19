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
import os, pathlib, shutil, subprocess

def sh(command):
    print("$", command, flush=True)
    subprocess.run(command, shell=True, check=True, executable="/bin/bash")

if not shutil.which("nvidia-smi"):
    raise SystemExit("No GPU. Set Accelerator to 'GPU T4 x2' in the right-hand panel, then Run All again.")
sh("nvidia-smi -L")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle gives two T4s; use one

repo = pathlib.Path("/kaggle/working/kernel-coach")
if repo.exists():
    shutil.rmtree(repo)
sh(f"git clone --depth 1 {REPO} {{repo}}")

# Kaggle's GPU image normally includes nvcc. If not, Ubuntu's package is new enough for sm_75.
places = [shutil.which("nvcc"), *map(str, pathlib.Path("/usr/local").glob("cuda*/bin/nvcc"))]
if not any(places):
    sh("apt-get update -qq && apt-get install -y -qq nvidia-cuda-toolkit")"""

RUN = 'sh(f"cd {repo} && python3 cloud/run_t4.py --out /kaggle/working/t4.json")'

SHOW = """\
import json
data = json.load(open("/kaggle/working/t4.json"))
print(data["tag"], "on", data["source"], "| CUDA", data["cuda"], "| counters:", data["profiling"])
for kernel, entry in data["kernels"].items():
    times = [row["median_ms"] for row in entry["versions"].values()]
    print(f"\\n{kernel} (size {entry['size']})")
    for name, row in entry["versions"].items():
        speedup, verdict = times[0] / row["median_ms"], "ok" if row["correct"] else "WRONG"
        print(f"  {name:28}{row['median_ms']:11.4f} ms {speedup:8.1f}x  {verdict}")
shutil.rmtree(repo)  # leaves only t4.json in the Output panel"""


def cell(kind: str, source: str, index: int) -> dict:
    base = {"cell_type": kind, "id": f"cell-{index}", "metadata": {}, "source": source.splitlines(keepends=True)}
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
