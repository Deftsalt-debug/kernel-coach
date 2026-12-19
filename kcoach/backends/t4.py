"""Read a complete hardware run. Metadata can establish consistency, not hardware authenticity."""

from .. import evidence, storage
from ..catalog import KERNELS, RESULTS

PATH = RESULTS / "t4.json"
NOT_RUN = "See cloud/README.md for the optional T4 run."


def check(data: dict) -> None:
    if data.get("tag") != "MEASURED" or not evidence.is_t4(data.get("source")):
        raise ValueError("expected a measurement from a Tesla T4")
    kernels = data.get("kernels")
    if not isinstance(kernels, dict) or kernels.keys() != KERNELS.keys():
        raise ValueError("expected results for all five kernels")
    ceiling = data.get("ceilings")
    if not isinstance(ceiling, dict):
        raise ValueError("missing ceilings")
    evidence.ceilings(ceiling)
    for name, entry in kernels.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{name}: missing result")
        evidence.series("t4", name, entry, complete=True)
        for row in entry["versions"].values():
            if row["reps"] != ceiling["reps"]:
                raise ValueError("inconsistent repetition count")


def load() -> dict | None:
    if not PATH.exists():
        return None
    data = storage.read(PATH)
    try:
        check(data)
    except ValueError as e:
        raise ValueError(f"results/t4.json: {e}") from e
    return data


def kernel(name: str) -> dict | None:
    data = load()
    return data and data["kernels"][name]
