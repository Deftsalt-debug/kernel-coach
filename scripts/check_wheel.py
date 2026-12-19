"""Build and install into a temporary, unrelated directory. Run consumer-facing commands there."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kcoach-wheel-") as target:
        cwd = Path(target).resolve()
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}

        def run(*args: str | Path, ok: int = 0) -> str:
            done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, env=env, timeout=240)
            if done.returncode != ok:
                raise RuntimeError(f"{args!r} exited {done.returncode}\n{done.stdout}\n{done.stderr}")
            return done.stdout

        run("uv", "build", ROOT, "--out-dir", cwd / "dist")
        (wheel,) = (cwd / "dist").glob("*.whl")
        install = cwd / "install"
        bin_dir = install / ("Scripts" if os.name == "nt" else "bin")
        run("uv", "venv", install, "--python", sys.executable)
        run("uv", "pip", "install", "--python", bin_dir / "python", wheel)
        cli = bin_dir / ("kcoach.exe" if os.name == "nt" else "kcoach")
        output = run(cli, "compare", "all")
        for label in ("MODELED by", "SIMULATED by", "MEASURED on"):
            if output.count(label) < 5:
                raise RuntimeError(f"missing {label} results in the installed package")
        run(cli, "validate")
        run(cli, "report", "--check")
        dashboard = Path(run(cli, "report").strip().removeprefix("Verified "))
        if not dashboard.is_relative_to(install) or not dashboard.is_file():
            raise RuntimeError(f"missing installed dashboard: {dashboard}")
        if len(list((dashboard.parents[1] / "docs").glob("*/v*.md"))) != 20:
            raise RuntimeError("incomplete lessons in wheel")
        run(cli, "run", "histogram", "--backend", "lens", "--size", "1")
        run(cli, "run", "histogram", "--backend", "lens", ok=1)
        run(cli, "report", "--check")
        print(f"Verified {wheel.name} in a clean environment.")


if __name__ == "__main__":
    main()
