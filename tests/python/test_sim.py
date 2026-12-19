"""Tiny simulator logs exercise last-counter selection and the PTX join without Docker."""

import json

import pytest

from kcoach.backends import sim


def test_scientific_counters_and_fractional_percent():
    text = "blocks = 4\nblocks = 1.2e+05\ngpu_tot_occupancy = 82.35% \n"
    assert sim.last(text, "blocks") == 120000
    assert sim.last(text, "gpu_tot_occupancy") == 82.35


@pytest.mark.parametrize("invalid", ["nan", "-inf", "1e900", "0.4", "-7", "1 banner", "23e"])
def test_last_invalid_counter_is_not_silently_truncated(invalid):
    with pytest.raises(ValueError, match="cycles"):
        sim.last("cycles = 10\ncycles = " + invalid, "cycles")


@pytest.mark.parametrize("line", ["", "Stall:0 W1:100 W32:1", "Stall:0 " + " ".join(f"W{i}:0" for i in range(1, 33))])
def test_missing_or_empty_warp_distribution(line):
    with pytest.raises(ValueError, match="distribution"):
        sim.warp_counts(line)


@pytest.fixture
def sample(tmp_path):
    folder = tmp_path / "transpose__v1_naive"
    folder.mkdir()
    status = {"exit": 0, "config": sim.CONFIG, "wall_seconds": 1}
    (folder / "status.json").write_text(json.dumps(status))
    (folder / "app.ptx").write_text("ld.global.f32 a, [b];\n")
    (folder / "gpgpu_inst_stats.txt").write_text("header\napp.ptx 1 : 1 0 0 0 0 4 1 0 0\n")
    app = {
        "size": 64,
        "kernel": "transpose",
        "version": "v1_naive",
        "correct": True,
        "error_over_tolerance": 0,
        "reps": 1,
    }
    counts = " ".join(f"W{i}:{int(i == 32)}" for i in range(1, 33))
    (folder / "run.log").write_text(f"""gpu_sim_cycle = 12
gpu_tot_sim_cycle = 12
gpu_tot_sim_insn = 96
gpu_tot_occupancy = 85.5%
gpu_tot_issued_cta = 4
L1D_total_cache_accesses = 0
L1D_total_cache_misses = 0
L2_total_cache_accesses = 4
L2_total_cache_misses = 3
gpgpu_n_mem_read_global = 4
gpgpu_n_mem_write_global = 0
gpgpu_n_shmem_bkconflict = 0
Stall:0 {counts}
KC_JSON {json.dumps(app)}
""")
    return folder


def test_parse_and_preserve_zero_cache_denominator(sample):
    row = sim.parse(sample)
    assert row["l1_hit_rate"] is None
    assert row["l2_hit_rate"] == 0.25
    assert row["simd_efficiency"] == 1
    assert row["ipc"] == 8
    assert row["classes"]["global load"] == {"warp_instructions": 1, "requests": 4}
    with pytest.raises(ValueError, match="published size"):
        sim.collect("transpose", ["v1_naive"], raw=sample.parent)


@pytest.mark.parametrize(
    ("filename", "before", "after", "message"),
    [
        ("gpgpu_inst_stats.txt", "ptx 1", "ptx 0", "PTX location"),
        ("run.log", "v1_naive", "v3_padded_tile", "single run"),
        ("run.log", "KC_JSON", "missing", "KC_JSON"),
        ("run.log", "gpu_tot_sim_cycle = 12", "gpu_tot_sim_cycle = 0", "counters"),
        ("run.log", "true", "false", "incorrect"),
        ("status.json", sim.CONFIG, "other", "configuration"),
    ],
)
def test_failed_or_mismatched_evidence(sample, filename, before, after, message):
    path = sample / filename
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match=message):
        sim.parse(sample)
