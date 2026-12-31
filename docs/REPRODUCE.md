# Reproducing the results

## Check the recorded run

Install [uv](https://docs.astral.sh/uv/), Make, a C++17 compiler and Node 22 or later. The project pins Python 3.12 and uses a lockfile for each language. `make setup` installs Python and JavaScript dependencies. GPU tools are optional.

```sh
make setup
npx playwright install chromium
make verify
```

`make verify` runs the CPU shim, Python tests, lint, type checks, report freshness, installed wheel checks and the offline dashboard tests. Use `JOBS=2 make verify` on a smaller machine. CI also compiles CUDA for sm_75 and typechecks and compiles the Swift host. GPU timing runs are manual.

The missing-barrier tests reuse compiled binaries in the local pytest cache. Every run executes each altered kernel until it produces a wrong answer or exhausts the test cases. The normal CPU runner always checks every size and lane order. To force a clean compile, run `uv run --locked pytest --cache-clear tests/python/test_cpp_runner.py`. Use `-p no:cacheprovider` to keep builds temporary.

The installed wheel includes a read-only copy of the evidence and lessons. Use `kcoach compare all`, `kcoach validate` or `kcoach report` to find the verified dashboard. Small explicit-size Warp Lens runs are also available. Use a source checkout to save new results.

## Collect fresh evidence

Use a disposable checkout before `make all`. This full sequence rebuilds simulator, model and Mac results, updates the dashboard and reruns the checks. It may take over an hour on Apple Silicon. Docker is needed for `make sim` and `make ptxas`. Metal needs an Apple GPU and Apple's command line tools. Install Chromium as above first.

## Simulated results (GPGPU-Sim)

```bash
make sim
```

The first run builds the image: an NVIDIA CUDA 11.8 base (several GB) plus GPGPU-Sim compiled for
linux/amd64, which Apple Silicon runs under emulation. Then every version is compiled with nvcc and
simulated for one launch. Expect about 30 minutes with four simulations at a time. To run one kernel:

```bash
uv run --locked kcoach run transpose --backend sim
```

Logs, PTX and per-line counters stay in a fresh directory under `build/sim/`. An explicit `--size` puts logs in `build/sim-adhoc/` and leaves published results alone. Only the parsed JSON goes to `results/sim/`.

### Where to look in GPGPU-Sim's source

Paths are relative to `/opt/gpgpu-sim` in the image, at commit `c3eeb6d`.

| Question | Where |
|---|---|
| The Turing configuration | `configs/tested-cfgs/SM75_RTX2060/gpgpusim.config` |
| How requests are coalesced (32-byte sectors from Maxwell on) | `src/abstract_hardware_model.cc`, `memory_coalescing_arch` |
| How global atomics split when lanes collide | same file, `memory_coalescing_arch_atomic` |
| How bank conflicts become cycles | same file, `generate_mem_accesses`; counted in `src/gpgpu-sim/shader.cc`, `ldst_unit::shared_cycle` |
| How many blocks fit on an SM | `src/gpgpu-sim/shader.cc`, `shader_core_config::max_cta` |
| What occupancy means (only SMs with active warps count) | `src/gpgpu-sim/shader.cc`, `get_current_occupancy` |
| Columns of `gpgpu_inst_stats.txt` | `src/cuda-sim/ptx-stats.cc`, `ptx_file_line_stats_write_file` |

Two practical notes:

- Don't compile with `-lineinfo`. nvcc 11.8 then emits `.loc … inlined_at`, which GPGPU-Sim's PTX
  parser rejects.
- Link with `-cudart shared`. GPGPU-Sim works by replacing `libcudart.so`.

The config models an RTX 2060 (30 SMs). It's the Turing config GPGPU-Sim ships that is closest to the
T4, which has 40 SMs of the same generation and different clocks and memory. So simulated cycles
compare one version with another. They don't predict T4 times.

## Modeled results (Warp Lens)

```bash
make lens
```

This runs the numba-cuda ports on a CPU simulator and takes about 30 minutes. numba-cuda dropped macOS
after 0.20.1, so that version is pinned. Then compare the two:

```bash
make validate
```

## Measured results (Apple GPU)

Quit other apps and plug in the Mac, then:

```bash
make metal
```

## Measured results (T4)

See [the optional T4 run](T4.md).

## After any new result

```bash
make report
```

This regenerates the dashboard, agreement file, tables and code diffs. Use `uv run --locked kcoach report --check` for a read-only comparison. Review the prose after each new run.
