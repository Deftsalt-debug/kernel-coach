"""Reading and writing results. Every file carries one tag that says where its numbers came from."""

import json
from pathlib import Path

from .catalog import RESULTS

TAGS = ("MEASURED", "SIMULATED", "MODELED")


def path_for(backend: str, kernel: str) -> Path:
    return RESULTS / backend / f"{kernel}.json"


def save(path: Path, data: dict) -> None:
    if data.get("tag") not in TAGS or not data.get("source"):
        raise ValueError(f"{path.name}: results need a tag from {TAGS} and a source")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def load(backend: str, kernel: str) -> dict | None:
    path = path_for(backend, kernel)
    return json.loads(path.read_text()) if path.exists() else None


def update_versions(backend: str, kernel: str, header: dict, versions: dict) -> dict:
    """Merge newly run versions into a result file. A changed header discards the old numbers."""
    old = load(backend, kernel) or {}
    same = all(old.get(k) == v for k, v in header.items())
    data = {**header, "versions": {**(old.get("versions", {}) if same else {}), **versions}}
    data["versions"] = dict(sorted(data["versions"].items()))
    save(path_for(backend, kernel), data)
    return data
