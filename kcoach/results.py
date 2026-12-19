"""One result file covers one backend, kernel and problem size."""

from pathlib import Path

from . import evidence, storage
from .catalog import KERNELS, RESULTS


def path_for(backend: str, kernel: str) -> Path:
    if backend not in ("lens", "sim", "metal") or kernel not in KERNELS:
        raise ValueError("unknown result series")
    return RESULTS / backend / f"{kernel}.json"


def save(path: Path, data: dict) -> None:
    evidence.header(data)
    storage.write(path, storage.encode(data))


def load(backend: str, kernel: str, *, complete: bool = False) -> dict | None:
    path = path_for(backend, kernel)
    if not path.exists():
        return None
    data = storage.read(path)
    evidence.series(backend, kernel, data, complete=complete)
    return data


def require(backend: str, kernel: str) -> dict:
    data = load(backend, kernel, complete=True)
    if data is None:
        raise ValueError(f"missing {backend}/{kernel}.json, run kcoach run {kernel} --backend {backend}")
    return data


def update_versions(backend: str, kernel: str, header: dict, versions: dict) -> dict:
    """Keep previous rows only if the source, size and tag still match."""
    old = load(backend, kernel) or {}
    same = all(old.get(k) == v for k, v in header.items())
    combined = {**(old.get("versions", {}) if same else {}), **versions}
    data = {**header, "versions": dict(sorted(combined.items()))}
    evidence.series(backend, kernel, data, complete=False)
    save(path_for(backend, kernel), data)
    return data


def ladder_set(backend: str) -> dict[str, dict]:
    """A report has one source caption per backend. Reject mixed machines or configurations."""
    data = {k: require(backend, k) for k in KERNELS}
    if len({record["source"] for record in data.values()}) != 1:
        raise ValueError(f"{backend}: results from different sources, run all five on the same backend")
    return data
