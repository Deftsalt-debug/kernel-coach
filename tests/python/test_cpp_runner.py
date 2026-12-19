"""The C++ runner must fail when a kernel is broken. Delete each barrier in turn and check that it does."""

import os
import re
import shutil
import subprocess
import sys

import pytest

from kcoach.catalog import ROOT

sys.path.insert(0, str(ROOT / "tests/cpp"))
from translate import split_top_level, translate

CXX = os.environ.get("CXX", "c++")
CPP = ROOT / "tests/cpp"
FLAGS = ["-std=c++17", "-O1", "-w", "-DKC_TEST_RUNNER", f"-I{CPP / 'shim'}", f"-I{ROOT / 'kernels/common'}"]
BARRIER = re.compile(r"__syncthreads\(\);")

MUTANTS = [
    pytest.param(path, i, id=f"{path.parent.name}/{path.stem}-barrier{i}")
    for path in sorted((ROOT / "kernels").glob("*/v*.cu"))
    for i in range(len(BARRIER.findall(path.read_text())))
]


@pytest.fixture(scope="session")
def runner_object(tmp_path_factory):
    if shutil.which(CXX) is None:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("cpp") / "runner.o"
    subprocess.run([CXX, *FLAGS, "-c", str(CPP / "runner.cpp"), "-o", str(out)], check=True)
    return out


@pytest.mark.parametrize(("path", "index"), MUTANTS)
def test_removing_a_barrier_is_caught(path, index, runner_object, tmp_path):
    source = path.read_text()
    m = list(BARRIER.finditer(source))[index]
    (tmp_path / "mutant.cpp").write_text(translate(source[: m.start()] + source[m.end() :]))
    binary = tmp_path / "mutant"
    command = [CXX, *FLAGS, f"-I{path.parent}", str(tmp_path / "mutant.cpp"), str(runner_object), "-o", str(binary)]
    subprocess.run(command, check=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True)
    assert result.returncode != 0, "the runner passed a kernel with a missing barrier"


def test_launch_syntax_translation():
    assert split_top_level("dim3(a, b), dim3(c, d)") == ["dim3(a, b)", "dim3(c, d)"]
    assert translate("k<<<n, 256>>>(f(x), y);") == "shim::launch(n, 256, [&] { k(f(x), y); });"
