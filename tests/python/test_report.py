"""Contract of the CLI, evidence snapshot and read-only report check."""

from dataclasses import replace

import pytest

from kcoach import cli, report, results, storage, validate
from kcoach.catalog import KERNELS, RESULTS


@pytest.mark.parametrize("option", ["--size", "--jobs"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_nonpositive_run_flags_stop_before_starting_jobs(option, value, capsys):
    with pytest.raises(SystemExit) as code:
        cli.main(["run", "transpose", "--backend", "sim", option, value])
    assert code.value.code == 2
    assert "positive integer" in capsys.readouterr().err


def test_missing_inputs_are_errors_but_the_t4_is_optional(tmp_path, monkeypatch, capsys):
    assert cli.main(["compare", "sgemm"]) == 0
    assert "SIMULATED" in capsys.readouterr().out
    monkeypatch.setattr(results, "RESULTS", tmp_path)
    assert cli.main(["compare", "sgemm"]) == 1
    assert cli.main(["report", "--check"]) == 1
    error = capsys.readouterr().err
    assert "missing lens/reduction.json" in error
    assert "Traceback" not in error


def test_wheel_comparisons_do_not_overwrite_installed_files(monkeypatch, capsys):
    monkeypatch.setattr(cli, "BUNDLED", True)
    monkeypatch.setattr(storage, "write", lambda *_: pytest.fail("writing to a wheel"))
    assert cli.main(["run", "sgemm", "--backend", "lens"]) == 1
    assert "source checkout" in capsys.readouterr().err
    assert cli.main(["report"]) == 0
    assert "Verified" in capsys.readouterr().out


def test_size_override_is_in_memory_only(monkeypatch, capsys):
    monkeypatch.setattr(storage, "write", lambda *_: pytest.fail("adhoc run saved"))
    assert cli.main(["run", "histogram", "--backend", "lens", "--size", "1"]) == 0
    output = capsys.readouterr().out
    assert "1 byte, 256 bins" in output
    for v in KERNELS["histogram"].versions:
        assert v.name in output


def test_read_every_record_once_per_report(monkeypatch):
    seen = set()
    read = storage.read

    def record(path):
        assert path not in seen, path
        seen.add(path)
        return read(path)

    monkeypatch.setattr(storage, "read", record)
    data = report.render()
    assert RESULTS / "ptxas.json" in seen
    assert RESULTS / "metal/ceilings.json" in seen
    assert len(seen) == 17 + (RESULTS / "t4.json").exists()
    assert data[validate.PATH] == validate.PATH.read_text()


def test_refuse_mixed_machines_and_problem_sizes(monkeypatch):
    original = storage.read

    def switch(path):
        data = original(path)
        if path.name == "ceilings.json":
            data["source"] = "Other Mac"
        return data

    with monkeypatch.context() as patch:
        patch.setattr(storage, "read", switch)
        with pytest.raises(ValueError, match="different devices"):
            report.Snapshot.load()
    snapshot = report.Snapshot.load()
    snapshot.sim["transpose"]["size"] += 1
    with pytest.raises(ValueError, match="transpose: Warp Lens ran size"):
        validate.compare(snapshot.lens, snapshot.sim)


def test_different_series_sources_cannot_share_one_caption(monkeypatch):
    original = results.require

    def switch(backend, kernel):
        record = original(backend, kernel)
        if kernel == "transpose":
            record["source"] = "Alternate source"
        return record

    monkeypatch.setattr(results, "require", switch)
    with pytest.raises(ValueError, match="different sources"):
        report.Snapshot.load()


def test_report_mentions_regressions_and_ties():
    snapshot = report.Snapshot.load()
    kernel = KERNELS["transpose"]
    data = snapshot.metal["transpose"]
    a, b = [data["versions"][v.name] for v in (kernel.versions[0], kernel.versions[-1])]
    a["median_ms"], b["median_ms"] = 2, 3
    assert "50.0% more time" in report.time_change(data, kernel)
    b["median_ms"] = 2
    assert "same median" in report.time_change(data, kernel)
    b["median_ms"] = 1
    assert "50.0% less time" in report.time_change(data, kernel)


def test_source_label_cannot_break_the_dashboard_script():
    snapshot = report.Snapshot.load()
    attack = "</script><div>unsafe</div>&"
    page = report.dashboard(replace(snapshot, mac_roof={**snapshot.mac_roof, "source": attack}))
    assert attack not in page
    assert r"\u003c/script\u003e\u003cdiv\u003eunsafe" in page


def test_stale_files_and_bad_markers_are_detected_without_writes(tmp_path, monkeypatch, capsys):
    path = tmp_path / "report.md"
    path.write_text("keep this")
    monkeypatch.setattr(report, "render", lambda: {path: "fresh", tmp_path / "missing": "absent"})
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert cli.main(["report", "--check"]) == 1
    assert "report.md, missing" in capsys.readouterr().err
    assert path.read_text() == "keep this" and not (tmp_path / "missing").exists()
    block = "<!-- view:begin -->\ntext\n<!-- view:end -->"
    for bad in ("", block * 2, block.split("\n")[0]):
        with pytest.raises(ValueError, match="single view block"):
            report.replace_block(bad, "view", "updated")


def test_all_exercises_are_derived_from_the_current_markdown():
    from kcoach.lessons import read_lesson

    pages = report.lessons(report.Snapshot.load())
    assert len(pages) == 20
    for text in pages.values():
        reader = read_lesson(text)
        assert reader["question"] in text
        assert reader["answer"] in text
        assert reader["code"] in text
        assert "<!-- results:" not in reader["outcome"]
        with pytest.raises(ValueError, match="lesson"):
            read_lesson(text.replace("## The idea", "## Unknown"))
        with pytest.raises(ValueError, match="missing code or answer"):
            read_lesson(text.replace("</details>", ""))
