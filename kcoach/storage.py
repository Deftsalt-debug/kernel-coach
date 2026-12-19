"""Read unambiguous evidence and replace one complete file at a time."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate field {key!r}")
        obj[key] = value
    return obj


def _finite(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("expected a finite number")
    return number


def decode(raw: str, name: str) -> dict:
    try:
        data = json.loads(raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{name}: expected a JSON object")
    return data


def read(path: Path) -> dict:
    return decode(path.read_text(encoding="utf-8"), path.name)


def encode(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def write(path: Path, text: str) -> None:
    """Serialize before replacing, keeping the old file intact on a failed write."""
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlink at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", mode="w", encoding="utf-8", delete=False
        ) as temp:
            stage = Path(temp.name)
            temp.write(text)
        if path.is_file():
            stage.chmod(path.stat().st_mode & 0o777)
        stage.replace(path)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)
