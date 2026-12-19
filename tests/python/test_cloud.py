"""The parts of the Kaggle run that can be tested without a GPU."""

import json
import stat
import sys

import pytest

from kcoach.catalog import ROOT

sys.path.insert(0, str(ROOT / "cloud"))
import make_notebook
import run_t4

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
