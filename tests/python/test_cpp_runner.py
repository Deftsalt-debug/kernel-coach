"""The C++ runner must fail when a kernel is broken. Delete each barrier in turn and check that it does."""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from kcoach.catalog import ROOT
from tests.cpp.translate import split_top_level, translate

CXX = os.environ.get("CXX", "c++")
CPP = ROOT / "tests/cpp"
FLAGS = ["-std=c++17", "-O1", "-w", "-DKC_TEST_RUNNER", f"-I{CPP / 'shim'}", f"-I{ROOT / 'kernels/common'}"]
BARRIER = re.compile(r"__syncthreads\(\);")

MUTANTS = [
    pytest.param(path, i, id=f"{path.parent.name}/{path.stem}-barrier{i}")
    for path in sorted((ROOT / "kernels").glob("*/v*.cu"))
    for i in range(len(BARRIER.findall(path.read_text())))
]


def build_inputs() -> bytes:
    """Fingerprint the toolchain and headers shared by the mutation tests once per worker."""
    key = hashlib.sha256(subprocess.check_output([CXX, "--version"]))
    # Resolve the runner's system headers (including the C++ standard library) with the active compiler.
    key.update(subprocess.check_output([CXX, *FLAGS, "-DKC_MUTANT", "-E", str(CPP / "runner.cpp")]))
    # The kernels also include their own host.h files. Cover the same local headers as tests/cpp/Makefile.
    for header in sorted([*(CPP / "shim").glob("*.h"), *(ROOT / "kernels").glob("*/*.h")]):
        key.update(os.fsencode(header))
        key.update(hashlib.sha256(header.read_bytes()).digest())
    return key.digest()


def compile_cached(cache: Path, inputs: bytes, source: str, *args: str) -> Path:
    """Cache the executable or object, never the outcome of running it."""
    command = [CXX, *FLAGS, *args, "-x", "c++", "-"]
    # The link command includes the runner's input digest in the object filename.
    key = hashlib.sha256(inputs + os.fsencode(repr(command)) + source.encode()).hexdigest()
    target = cache / key
    if not target.exists():
        # xdist workers can compile the same runner. Publish only complete files.
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / "build"
            subprocess.run([*command, "-o", str(output)], input=source.encode(), check=True)
            output.replace(target)
    return target


@pytest.fixture(scope="session")
def runner_object(pytestconfig, tmp_path_factory):
    if shutil.which(CXX) is None:
        pytest.skip("no C++ compiler")
    provider = getattr(pytestconfig, "cache", None)
    try:
        cache = provider.mkdir("cpp") if provider else tmp_path_factory.mktemp("cpp")
    except OSError:
        cache = tmp_path_factory.mktemp("cpp")
    inputs = build_inputs()
    runner = compile_cached(cache, inputs, (CPP / "runner.cpp").read_text(), "-c", "-DKC_MUTANT")
    return cache, inputs, runner


@pytest.mark.parametrize(("path", "index"), MUTANTS)
def test_removing_a_barrier_is_caught(path, index, runner_object):
    source = path.read_text()
    m = list(BARRIER.finditer(source))[index]
    mutant = translate(source[: m.start()] + source[m.end() :])
    cache, inputs, runner = runner_object
    binary = compile_cached(cache, inputs, mutant, f"-I{path.parent}", str(runner))
    result = subprocess.run([str(binary)], capture_output=True, text=True)
    assert result.returncode == 1 and f"FAIL {path.parent.name}/{path.stem} size=" in result.stdout, result


def test_build_cache_keys_and_failed_compiles(tmp_path, monkeypatch):
    def compile_stub(command, *, input, check):
        # The output can exist before the compiler reports an error.
        Path(command[-1]).write_bytes(input)
        if input == b"broken":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", compile_stub)
    first = compile_cached(tmp_path, b"headers", "source")
    assert first.read_bytes() == b"source"
    assert compile_cached(tmp_path, b"headers", "changed") != first
    assert compile_cached(tmp_path, b"new headers", "source") != first
    assert compile_cached(tmp_path, b"headers", "source", "-DNEW") != first
    with pytest.raises(subprocess.CalledProcessError):
        compile_cached(tmp_path, b"headers", "broken")
    assert len(list(tmp_path.iterdir())) == 4

    def unexpected_build(*args, **kwargs):
        pytest.fail("cache hit should not invoke the compiler")

    monkeypatch.setattr(subprocess, "run", unexpected_build)
    assert compile_cached(tmp_path, b"headers", "source") == first


def test_launch_syntax_translation():
    assert split_top_level("dim3(a, b), dim3(c, d)") == ["dim3(a, b)", "dim3(c, d)"]
    assert translate("k<<<n, 256>>>(f(x), y);") == "shim::launch(n, 256, [&] { k(f(x), y); });"
