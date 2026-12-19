"""kcoach run | compare | report | validate"""

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from . import results, validate
from .backends import metal, sim, t4
from .catalog import BUNDLED, KERNELS


def table(head: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for i, r in enumerate([head, *rows]):
        cells = [str(c).ljust(w) if j == 0 else str(c).rjust(w) for j, (c, w) in enumerate(zip(r, widths, strict=True))]
        print("  ".join(cells).rstrip())
        if i == 0:
            print("  ".join("-" * w for w in widths))


def percent(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def show_lens(kernel: str, data: dict) -> None:
    print(f"\n{data['tag']} by {data['source']}, {KERNELS[kernel].describe_size(data['size'])}")
    rows = []
    for v in KERNELS[kernel].versions:
        if r := data["versions"].get(v.name):
            occ = min(o["fraction"] for o in r["occupancy"].values())
            rows.append([v.name, f"{r['global_requests']:,}", f"{r['bank_conflict_passes']:,}",
                         percent(r["simd_efficiency"]), percent(occ)])  # fmt: skip
    table(["version", "32B requests", "conflict passes", "SIMD eff.", "max occupancy"], rows)


def show_sim(kernel: str, data: dict) -> None:
    print(f"\n{data['tag']} by {data['source']}, {KERNELS[kernel].describe_size(data['size'])}")
    rows = []
    for v in KERNELS[kernel].versions:
        if r := data["versions"].get(v.name):
            traffic = r["global_reads_past_l1"] + r["global_writes_past_l1"]
            rates = [percent(r[key]) for key in ("achieved_occupancy", "l1_hit_rate", "l2_hit_rate")]
            rows.append(
                [
                    v.name,
                    f"{r['cycles']:,}",
                    f"{r['ipc']:.0f}",
                    *rates,
                    f"{traffic:,}",
                    f"{r['bank_conflict_cycles']:,}",
                ]
            )
    table(["version", "cycles", "IPC", "occupancy", "L1 hits", "L2 hits", "past L1", "conflict cycles"], rows)


def show_measured(kernel: str, source: str, data: dict) -> None:
    print(f"\nMEASURED on {source}, {KERNELS[kernel].describe_size(data['size'])}")
    rows = []
    for v in KERNELS[kernel].versions:
        if r := data["versions"].get(v.name):
            rows.append([v.name, f"{r['median_ms']:.4f}", f"{r['min_ms']:.4f}", f"{r['max_ms']:.4f}", str(r["reps"])])
    table(["version", "median ms", "min ms", "max ms", "runs"], rows)


def show(kernel: str, backend: str) -> bool:
    if backend == "t4-results":
        hardware = t4.load()
        if hardware:
            show_measured(kernel, hardware["source"], hardware["kernels"][kernel])
        else:
            print(f"\nT4: not run. {t4.NOT_RUN}")
        return bool(hardware)
    data = results.load(backend, kernel, complete=True)
    if data is None:
        print(f"\n{backend}: not run. Use `kcoach run {kernel} --backend {backend}`.")
        return False
    if backend == "metal":
        show_measured(kernel, data["source"], data)
    else:
        {"lens": show_lens, "sim": show_sim}[backend](kernel, data)
    return True


def _lens_worker(job: tuple[str, int | None]) -> dict:
    from .backends import lens

    kernel, size = job
    versions = {}
    header: dict = {}
    for v in KERNELS[kernel].versions:
        row = lens.run(kernel, v.name, size, store=False)
        meta = {key: row.pop(key) for key in ("tag", "source", "size")}
        if header and meta != header:
            raise ValueError(f"inconsistent trace metadata for {kernel}")
        header = meta
        versions[v.name] = row
    return {**header, "versions": versions}


def cmd_run(a: argparse.Namespace) -> int:
    kernels = list(KERNELS) if a.kernel == "all" else [a.kernel]
    if a.size is not None:
        if a.backend not in ("sim", "lens"):
            raise ValueError("--size applies only to sim and lens")
        for kernel in kernels:
            KERNELS[kernel].check_size(a.size)
    if BUNDLED and not (a.backend == "t4-results" or (a.backend == "lens" and a.size is not None)):
        raise ValueError("use a source checkout for saved runs, Docker or Metal. Try compare all or lens with --size")
    if a.backend == "lens":
        # Finish every requested variant before replacing any of the saved traces.
        jobs = [(k, a.size) for k in kernels]
        if len(jobs) == 1:
            done = [_lens_worker(jobs[0])]
        else:
            with ProcessPoolExecutor(min(a.jobs, len(jobs))) as pool:
                done = list(pool.map(_lens_worker, jobs))
        for k, batch in zip(kernels, done, strict=True):
            if a.size is None:
                results.update_versions(
                    "lens", k, {key: batch[key] for key in ("tag", "source", "size")}, batch["versions"]
                )
            show_lens(k, batch)
        return 0
    if a.backend == "sim":
        for k in kernels:
            data = sim.run(k, [v.name for v in KERNELS[k].versions], a.jobs, a.size)
            show_sim(k, data)
        return 0
    if a.backend == "metal":
        metal.run([*kernels, "ceilings"] if a.kernel == "all" else kernels)
    ok = [show(k, a.backend) for k in kernels]
    return 0 if all(ok) else 1


def cmd_compare(a: argparse.Namespace) -> int:
    complete = True
    for k in list(KERNELS) if a.kernel == "all" else [a.kernel]:
        print(f"\n=== {KERNELS[k].title} ===")
        for backend in ("lens", "sim", "metal", "t4-results"):
            if not show(k, backend) and backend != "t4-results":
                complete = False
    return 0 if complete else 1


def cmd_validate(a: argparse.Namespace) -> int:
    data = validate.build()
    print(f"Warp Lens ({data['tags']['lens']}) vs GPGPU-Sim ({data['tags']['sim']}), within {validate.THRESHOLD:.0%}\n")
    table(["quantity", "agree", "compared"], [[k, *map(str, v)] for k, v in validate.summary(data).items()])
    print("\nDisagreements")
    rows = []
    for k, versions in data["kernels"].items():
        for v, items in versions.items():
            rows += [[f"{k}/{v}", r["metric"], f"{r['lens']:.4g}", f"{r['sim']:.4g}", r["cause"] or "UNEXPLAINED"]
                     for r in items if not r["agrees"]]  # fmt: skip
    table(["version", "quantity", "lens", "sim", "cause"], rows)
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from . import report

    if a.check or BUNDLED:
        stale = report.stale()
        if stale:
            raise ValueError("stale report files: " + ", ".join(stale))
        print(f"Verified {report.INDEX}")
    else:
        print(f"Wrote {report.build()}")
    return 0


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kcoach", description="Run, compare and explain the kernel ladders.")
    sub = ap.add_subparsers(required=True)
    names = [*KERNELS, "all"]

    p = sub.add_parser("run", help="run one kernel's versions on a backend")
    p.add_argument("kernel", choices=names)
    p.add_argument("--backend", required=True, choices=["sim", "lens", "metal", "t4-results"])
    p.add_argument("--jobs", type=positive, default=4, help="parallel simulations or tracers")
    p.add_argument("--size", type=positive, help="try another problem size; the result is shown but not stored")
    p.set_defaults(run=cmd_run)

    p = sub.add_parser("compare", help="show every backend's stored numbers for a kernel")
    p.add_argument("kernel", choices=names)
    p.set_defaults(run=cmd_compare)

    sub.add_parser("validate", help="compare Warp Lens with GPGPU-Sim").set_defaults(run=cmd_validate)
    p = sub.add_parser("report", help="refresh the offline report in a checkout or verify an installed copy")
    p.add_argument("--check", action="store_true", help="compare generated files without modifying them")
    p.set_defaults(run=cmd_report)

    a = ap.parse_args(argv)
    try:
        return a.run(a)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"kcoach: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
