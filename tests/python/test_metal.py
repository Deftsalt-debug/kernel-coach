"""Exercise the macOS host contract on machines without Metal."""

import json
from types import SimpleNamespace

import pytest

from kcoach import results
from kcoach.backends import metal


def output() -> list[dict]:
    prior = results.require("metal", "transpose")
    return [
        {"device": "Apple test GPU"},
        *[dict(row, kernel="transpose", version=name, size=prior["size"]) for name, row in prior["versions"].items()],
    ]


def encoded(rows):
    return "\n".join(json.dumps(row) for row in rows)


@pytest.mark.parametrize("failure", ["empty", "partial", "duplicate", "wrong", "size", "kernel", "invalid"])
def test_metal_batch_is_checked_before_writing(failure):
    rows = output()
    if failure == "empty":
        rows.clear()
    elif failure == "partial":
        rows.pop()
    elif failure == "duplicate":
        rows[2] = rows[1]
    elif failure == "wrong":
        rows[2]["correct"] = False
    elif failure == "size":
        rows[2]["size"] += 32
    elif failure == "kernel":
        rows[2]["kernel"] = "sgemm"
    else:
        rows[1]["median_ms"] = float("inf")
    with pytest.raises(ValueError):
        metal.parse_run(encoded(rows), ["transpose"])


def test_smoke_run_and_busy_mac_cannot_replace_timings(monkeypatch, tmp_path):
    monkeypatch.setattr(metal, "RESULTS", tmp_path)
    monkeypatch.setattr(metal, "build", lambda: None)
    monkeypatch.setattr(metal, "chip", lambda: "Apple test GPU (Mac)")
    monkeypatch.setattr(metal, "wait_until_quiet", lambda: None)
    process = SimpleNamespace(returncode=0, stdout=encoded(output()))
    monkeypatch.setattr(metal.subprocess, "run", lambda *args, **kw: process)
    monkeypatch.setattr(metal, "busy_count", lambda: 1)
    assert len(metal.run(["transpose"], small=True)) == 2
    with pytest.raises(RuntimeError, match="busy"):
        metal.run(["transpose"])
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(metal, "busy_count", lambda: 0)
    metal.run(["transpose"])
    record = json.loads((tmp_path / "metal/transpose.json").read_text())
    assert set(record["versions"]) == set(metal.versions("transpose"))
    assert record["source"] == "Apple test GPU (Mac)"
