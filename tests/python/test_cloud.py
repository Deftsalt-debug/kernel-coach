"""The parts of the Kaggle run that can be tested without a GPU."""

import json
import stat
from types import SimpleNamespace

import pytest

from cloud import make_notebook, run_t4
from kcoach.backends import t4
from kcoach.catalog import ROOT

HEADER = (
    '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size",'
    '"Section Name","Metric Name","Metric Unit","Metric Value"'
)


def fake_ncu(tmp_path, body: str, code: int = 0):
    path = tmp_path / "ncu"
    path.write_text(f"#!/bin/sh\ncat <<'EOF'\n{body}\nEOF\nexit {code}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_counters_are_summed_and_rates_averaged_over_kernels(tmp_path):
    def row(i, name, value):
        return f'"{i}","1","app","h","k","1","7","(256, 1, 1)","(4, 1, 1)","Command line","{name}","","{value}"'

    body = "\n".join(
        [
            "==PROF== Connected to process 1",
            "KC_JSON {}",
            HEADER,
            row(0, "dram__bytes.sum", "1,000"),
            row(0, "l1tex__t_sector_hit_rate.pct", "40"),
            row(1, "dram__bytes.sum", "500"),
            row(1, "l1tex__t_sector_hit_rate.pct", "60"),
        ]
    )
    assert run_t4.profile(fake_ncu(tmp_path, body), tmp_path / "app") == {
        "dram_bytes": 1500,
        "l1_sector_hit_percent": 50,
    }


def test_denied_profiling_raises_so_the_caller_can_fall_back(tmp_path):
    ncu = fake_ncu(tmp_path, "==ERROR== ERR_NVGPUCTRPERM: the user does not have permission", code=1)
    with pytest.raises(RuntimeError, match="PERM"):
        run_t4.profile(ncu, tmp_path / "app")


def test_committed_notebook_is_current_and_its_code_compiles():
    saved = json.loads((ROOT / "cloud/kaggle_t4.ipynb").read_text())
    assert saved == make_notebook.notebook()
    for c in saved["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), c["id"], "exec")


@pytest.fixture
def pretend_hardware(monkeypatch, tmp_path):
    """Keep all build products and reports in this test's directory."""
    monkeypatch.setattr(run_t4, "BUILD", tmp_path / "binaries")
    monkeypatch.setattr(t4, "PATH", tmp_path / "published.json")
    monkeypatch.setenv("PATH", "/unused")
    monkeypatch.setattr(run_t4, "find", lambda tool, *_: "fake/nvcc" if tool == "nvcc" else None)
    monkeypatch.setattr(run_t4, "gpu_details", lambda: None)
    monkeypatch.setattr(run_t4.subprocess, "run", lambda *args, **kw: SimpleNamespace(stdout="release 11.8"))

    def collect(binary, *args):
        device = "Tesla T4"
        if binary.name == "ceilings":
            return dict(device=device, kernel="ceilings", gflops=1, triad_gbytes_per_s=2, read_gbytes_per_s=3, reps=30)
        kernel, version = binary.name.split("__")
        n = 64
        flops = {"reduction": n, "sgemm": 2 * n**3, "softmax": 5 * n * 512}.get(kernel, 0)
        return dict(
            kernel=kernel,
            version=version,
            size=n,
            device=device,
            flops=flops,
            reps=30,
            median_ms=2,
            min_ms=1,
            max_ms=3,
            correct=True,
            error_over_tolerance=0,
        )

    monkeypatch.setattr(run_t4, "execute", collect)
    return collect


def test_successful_collector_covers_the_catalog(pretend_hardware):
    assert run_t4.main([]) == 0
    data = t4.load()
    assert data and data["tag"] == "MEASURED" and data["cuda"] == "11.8"
    assert sum(len(k["versions"]) for k in data["kernels"].values()) == 20


@pytest.mark.parametrize("mode", ["failure", "wrong", "device", "size"])
def test_failed_batch_cannot_replace_a_previous_file(pretend_hardware, monkeypatch, mode):
    t4.PATH.write_text("previous")

    def bad(binary, *args):
        row = pretend_hardware(binary, *args)
        if binary.name.endswith("v3_per_warp"):
            if mode == "failure":
                raise RuntimeError("device error")
            row.update({"wrong": {"correct": False}, "device": {"device": "other"}, "size": {"size": 2048}}[mode])
        return row

    monkeypatch.setattr(run_t4, "execute", bad)
    with pytest.raises((ValueError, RuntimeError)):
        run_t4.main([])
    assert t4.PATH.read_text() == "previous"


@pytest.mark.parametrize("flag", [["--any-gpu"], ["--size", "64"]])
def test_explicit_rehearsal_is_never_measured_even_on_a_t4(pretend_hardware, flag, tmp_path):
    out = tmp_path / "rehearsal.json"
    assert run_t4.main([*flag, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["tag"] == "REHEARSAL"
    with pytest.raises(SystemExit):
        run_t4.main([*flag, "--out", str(t4.PATH)])
    assert not t4.PATH.exists()


@pytest.mark.parametrize("option", ["--reps", "--jobs", "--size"])
def test_bad_counts_stop_before_compiling(option):
    with pytest.raises(SystemExit) as error:
        run_t4.main([option, "0"])
    assert error.value.code == 2


def test_ambiguous_binary_output_stops_collection():
    with pytest.raises(ValueError):
        run_t4.first_json("KC_JSON {}\nKC_JSON {}\n")


def test_emulated_event_clock_never_produces_hardware_rates(pretend_hardware, tmp_path, monkeypatch):
    def emulated(binary, *args):
        row = pretend_hardware(binary, *args)
        row["device"] = "GPGPU-Sim test fixture"
        if binary.name != "ceilings":
            row.update(min_ms=0, median_ms=0, max_ms=0)
        return row

    out = tmp_path / "dry.json"
    monkeypatch.setattr(run_t4, "execute", emulated)
    assert run_t4.main(["--any-gpu", "--out", str(out)]) == 0
    record = json.loads(out.read_text())
    assert record["timer"] is None and record["ceilings"] is None
    for batch in record["kernels"].values():
        assert all("median_ms" not in row and row["correct"] for row in batch["versions"].values())
    with pytest.raises(ValueError, match="T4"):
        t4.check(record)


def test_t4_with_no_timing_stops_instead_of_becoming_a_rehearsal(pretend_hardware, monkeypatch):
    def broken_clock(binary, *args):
        row = pretend_hardware(binary, *args)
        row.update(min_ms=0, median_ms=0, max_ms=0)
        return row

    monkeypatch.setattr(run_t4, "execute", broken_clock)
    with pytest.raises(ValueError, match="min_ms"):
        run_t4.main([])
    assert not t4.PATH.exists()
