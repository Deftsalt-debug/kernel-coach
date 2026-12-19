"""The honesty rules, as tests: every stored number has a tag, a source and a correct answer behind it."""

import json

import pytest

from kcoach import report, results, storage, validate
from kcoach.backends import metal, t4
from kcoach.catalog import KERNELS, RESULTS, ROOT

TAG_FOR = {"lens": "MODELED", "sim": "SIMULATED", "metal": "MEASURED"}


@pytest.mark.parametrize("backend", TAG_FOR)
@pytest.mark.parametrize("kernel", KERNELS)
def test_every_result_is_tagged_correct_and_complete(backend, kernel):
    data = results.require(backend, kernel)
    assert data["tag"] == TAG_FOR[backend]
    assert data["source"]
    expected = metal.versions(kernel) if backend == "metal" else [v.name for v in KERNELS[kernel].versions]
    assert sorted(data["versions"]) == sorted(expected)
    for r in data["versions"].values():
        assert r["correct"] is True
        assert r["error_over_tolerance"] <= 1
        if backend == "metal":
            assert r["reps"] >= 20
            assert r["busy_processes"] == [], "timed while something else was running"


def test_untagged_results_are_refused(tmp_path):
    with pytest.raises(ValueError, match="tag"):
        results.save(tmp_path / "x.json", {"source": "a guess", "versions": {}})


def test_t4_file_must_come_from_a_t4(tmp_path, monkeypatch):
    monkeypatch.setattr(t4, "PATH", tmp_path / "t4.json")
    assert t4.load() is None
    t4.PATH.write_text(json.dumps({"tag": "REHEARSAL", "source": "GPGPU-Sim", "kernels": {}}))
    with pytest.raises(ValueError, match="T4"):
        t4.load()


def test_every_disagreement_has_a_cause():
    data = json.loads(validate.PATH.read_text())
    for kernel, versions in data["kernels"].items():
        assert set(versions) == {v.name for v in KERNELS[kernel].versions}
        for version, rows in versions.items():
            for r in rows:
                assert r["agrees"] or r["cause"] in validate.CAUSES, f"{kernel}/{version}: {r['metric']} is unexplained"


def test_derived_files_are_up_to_date(monkeypatch):
    """Run the freshness check without touching a file, even under a parallel test runner."""
    monkeypatch.setattr(storage, "write", lambda *_: pytest.fail("freshness check wrote to the checkout"))
    rendered = report.render()
    assert len(rendered) == 5 + sum(len(k.versions) for k in KERNELS.values())
    assert set(rendered) >= {
        report.INDEX,
        ROOT / "README.md",
        ROOT / "docs/RESULTS.md",
        ROOT / "docs/VALIDATION.md",
        validate.PATH,
    }
    assert report.changed(rendered) == []


def test_results_hold_no_raw_simulator_output():
    assert sum(p.stat().st_size for p in RESULTS.rglob("*.json")) < 1_000_000


@pytest.mark.parametrize("kernel", KERNELS)
def test_trace_sites_still_point_to_port_accesses(kernel):
    # Traces include source coordinates. Moving a port can invalidate a result without changing its values.
    lines = (ROOT / "kcoach/ports" / f"{kernel}.py").read_text().splitlines()
    record = results.require("lens", kernel)
    for row in record["versions"].values():
        for site in row["sites"]:
            assert 0 < site["line"] <= len(lines)
            source = lines[site["line"] - 1].strip()
            assert "[" in source or "atomic" in source, (kernel, site["line"], source)
            if site["array"].startswith("shared@"):
                allocation = int(site["array"].split("@")[1])
                assert 0 < allocation <= len(lines)
                assert "shared.array" in lines[allocation - 1]
