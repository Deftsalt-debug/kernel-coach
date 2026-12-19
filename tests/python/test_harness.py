"""Check the exact argument parser used by the CUDA hosts, with the local runtime shim."""

import os
import subprocess

import pytest

from kcoach.catalog import ROOT


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    folder = tmp_path_factory.mktemp("host")
    source = folder / "parse.cpp"
    source.write_text(
        '#include "harness.h"\nint main(int argc, char** argv) {\n'
        '    auto opt = kc::parse(argc, argv);\n    kc::check_extent("sgemm", opt.size);\n'
        '    std::printf("%d %d %d\\n", opt.size, opt.reps, opt.warmup);\n}\n'
    )
    binary = folder / "parse"
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            "-I",
            ROOT / "tests/cpp/shim",
            "-I",
            ROOT / "kernels/common",
            source,
            "-o",
            binary,
        ],
        check=True,
    )
    return binary


def test_arguments(host):
    assert subprocess.check_output([host], text=True).strip() == "0 20 3"
    args = ["--warmup", "0", "--size", "63", "--reps", "2"]
    assert subprocess.check_output([host, *args], text=True).strip() == "63 2 0"


@pytest.mark.parametrize(
    "args",
    [
        "--reps 0",
        "--size",
        "--warmup -1",
        "--size 0",
        "--reps 2xx",
        "--reps 2147483647",
        "--size 46337",
        "--size 1099511627776",
        "--unknown 10",
    ],
)
def test_bad_argument_exits_before_allocating(host, args):
    result = subprocess.run([host, *args.split()], capture_output=True)
    assert result.returncode == 2
    assert b"--size" in result.stderr


@pytest.mark.parametrize("args", [[], ["0", "x/v1_demo:8"], ["1", "../a:8"], ["1", "x/v1_demo:0"]])
def test_simulator_rejects_invalid_batch_before_toolchain_setup(tmp_path, args):
    result = subprocess.run(["bash", ROOT / "sim/run.sh", tmp_path, *args], capture_output=True)
    assert result.returncode == 2
    assert list(tmp_path.iterdir()) == []
