"""Tests use explicit fake T4 records in memory only. They are never written to the project."""

import copy
from pathlib import Path

import pytest

from kcoach import evidence, results, storage
from kcoach.backends import t4
from kcoach.catalog import KERNELS


def fake_t4() -> dict:
    kernels = {}
    for k in KERNELS.values():
        n = k.sim_size
        flops = {"sgemm": 2 * n**3, "reduction": n, "softmax": 5 * n * 512}.get(k.name, 0)
        sample = {
            "correct": True,
            "error_over_tolerance": 0,
            "min_ms": 1,
            "median_ms": 2,
            "max_ms": 3,
            "reps": 30,
            "flops": flops,
        }
        kernels[k.name] = {"size": n, "versions": {v.name: sample.copy() for v in k.versions}}
    return {
        "tag": "MEASURED",
        "source": "Tesla T4",
        "kernels": kernels,
        "ceilings": {"gflops": 1, "read_gbytes_per_s": 2, "triad_gbytes_per_s": 3, "reps": 30},
    }


def test_optional_device_and_every_version_must_match():
    data = fake_t4()
    t4.check(data)
    for name in ("T40", "sim T4", "T4\nother", None, "Apple M4", "RTX T400"):
        with pytest.raises(ValueError, match="T4"):
            t4.check({**data, "source": name})
    with pytest.raises(ValueError, match="five"):
        t4.check({**data, "kernels": {}})
    data["kernels"]["histogram"]["versions"].popitem()
    with pytest.raises(ValueError, match="missing versions"):
        t4.check(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("correct", False),
        ("correct", 1),
        ("median_ms", 4),
        ("reps", 0),
        ("min_ms", 0),
        ("flops", 2),
        ("error_over_tolerance", 1.4),
        ("min_ms", float("nan")),
        ("max_ms", float("inf")),
        ("reps", True),
    ],
)
def test_bad_time_or_failed_reference_never_reaches_a_chart(field, value):
    data = fake_t4()
    data["kernels"]["sgemm"]["versions"]["v1_naive"][field] = value
    with pytest.raises(ValueError, match="sgemm"):
        t4.check(data)


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"x":NaN}', '{"y":1e500}', "[2]"])
def test_ambiguous_json_is_rejected(text):
    with pytest.raises(ValueError, match="sample"):
        storage.decode(text, "sample")


def test_failed_rename_keeps_previous_evidence(tmp_path, monkeypatch):
    path = tmp_path / "old.json"
    path.write_text("previous")

    def full(*args):
        raise OSError("no space")

    monkeypatch.setattr(Path, "replace", full)
    with pytest.raises(OSError, match="space"):
        storage.write(path, "new")
    assert path.read_text() == "previous"
    assert list(tmp_path.iterdir()) == [path]


def test_reject_inconsistent_cycles_and_timings():
    sim = copy.deepcopy(results.require("sim", "softmax"))
    sim["versions"]["v1_three_pass"]["cycles"] += 1
    with pytest.raises(ValueError, match="cycle counts"):
        evidence.series("sim", "softmax", sim, complete=True)
    with pytest.raises(ValueError, match="tag"):
        evidence.series("metal", "softmax", sim, complete=True)


def test_do_not_mix_versions_from_different_devices(tmp_path, monkeypatch):
    original = results.require("metal", "histogram")
    first, last = list(original["versions"])
    path = tmp_path / "metal" / "histogram.json"
    monkeypatch.setattr(results, "RESULTS", tmp_path)
    results.save(path, original)
    header = dict(tag="MEASURED", source="Other machine", size=original["size"])
    current = results.update_versions("metal", "histogram", header, {first: original["versions"][first]})
    assert set(current["versions"]) == {first}
    with pytest.raises(ValueError, match="missing versions"):
        results.require("metal", "histogram")
    results.update_versions("metal", "histogram", header, {last: original["versions"][last]})
    assert results.require("metal", "histogram")["versions"] == original["versions"]


def test_t4_results_keep_their_own_sizes_and_replace_the_modeled_roof():
    from dataclasses import replace

    from kcoach import report

    snapshot = replace(report.Snapshot.load(), t4=fake_t4())
    payload = report.dashboard_data(snapshot)
    assert payload["sources"]["t4"] == "Tesla T4"
    roof = payload["roofline"]["roofs"][1]
    assert roof["tag"] == "MEASURED" and roof["gbytes_per_s"] == 3
    assert sum(p["machine"] == "T4" for p in payload["roofline"]["points"]) == 14
    assert "T4 input | Measured on T4" in report.headline(snapshot)
    for k in payload["kernels"]:
        assert k["t4Size"] == k["simSize"]
        assert all(v["t4"]["ms"] == 2 for v in k["versions"])
