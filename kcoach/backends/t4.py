"""MEASURED on a Kaggle T4: results/t4.json, written by cloud/run_t4.py."""

import json

from ..catalog import RESULTS

PATH = RESULTS / "t4.json"
NOT_RUN = "The T4 has not been run yet. See cloud/README.md for the steps, then put t4.json in results/."


def load() -> dict | None:
    if not PATH.exists():
        return None
    data = json.loads(PATH.read_text())
    if data.get("tag") != "MEASURED" or "T4" not in data.get("source", ""):
        raise ValueError("results/t4.json is not a measurement from a Tesla T4")
    return data


def kernel(name: str) -> dict | None:
    data = load()
    return data and data["kernels"].get(name)
