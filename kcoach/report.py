"""Rebuild everything derived from results/: the dashboard, and the diff and tables inside the docs."""

import difflib
import json
import re
from pathlib import Path

from . import results, validate
from .backends import ptxas, t4
from .backends.lens import SIM_SMS
from .catalog import KERNELS, RESULTS, ROOT, Kernel

# NVIDIA's published T4 figures: 40 SMs x 64 float32 lanes x 2 (FMA) x 1.59 GHz boost, and 320 GB/s of
# GDDR6. Used for the roofline until the notebook has measured both ceilings.
T4_SPEC = {
    "tag": "MODELED",
    "source": "published T4 specifications",
    "gflops": 40 * 64 * 2 * 1.59,
    "gbytes_per_s": 320.0,
}

# Bytes each kernel must move if every input is read once and every output written once, per FLOP.
# n is the problem size the hardware ran.
COMPULSORY_BYTES = {
    "reduction": lambda n: 4.0 * n,
    "sgemm": lambda n: 12.0 * n * n,
    "softmax": lambda n: 8.0 * n * 512,
}


def busy_sms(record: dict) -> int:
    """How many SMs GPGPU-Sim could give work to: one block is the smallest unit."""
    return min(SIM_SMS, record["blocks"] // len(record["kernel_cycles"]))


def ceilings(data: dict) -> dict:
    return {
        "gflops": data["gflops"],
        "gbytes_per_s": max(data["triad_gbytes_per_s"], data["read_gbytes_per_s"]),
    }


def roofline() -> dict:
    roofs, points = [], []
    mac = RESULTS / "metal/ceilings.json"
    if mac.exists():
        d = json.loads(mac.read_text())
        roofs.append({"name": "Mac", "tag": d["tag"], "source": d["source"], **ceilings(d)})
    t4_data = t4.load()
    roofs.append(
        {"name": "T4", "tag": "MEASURED", "source": t4_data["source"], **ceilings(t4_data["ceilings"])}
        if t4_data
        else {"name": "T4", **T4_SPEC}
    )
    for name, bytes_for in COMPULSORY_BYTES.items():
        for machine, data in (("Mac", results.load("metal", name)), ("T4", t4.kernel(name))):
            if not data:
                continue
            for v in KERNELS[name].versions:
                if r := data["versions"].get(v.name):
                    points.append(
                        {
                            "kernel": KERNELS[name].title,
                            "version": v.title,
                            "machine": machine,
                            "tag": "MEASURED",
                            "intensity": r["flops"] / bytes_for(data["size"]),
                            "gflops": r["flops"] / r["median_ms"] / 1e6,
                        }
                    )
    return {"roofs": roofs, "points": points}


def dashboard_data() -> dict:
    kernels = []
    for k in KERNELS.values():
        lens, sim, metal, t4k = (results.load("lens", k.name), results.load("sim", k.name),
                                 results.load("metal", k.name), t4.kernel(k.name))  # fmt: skip
        versions = []
        for v in k.versions:
            entry: dict = {"name": v.name, "title": v.title, "doc": f"../docs/{k.name}/{v.name}.md"}
            if lens and (r := lens["versions"].get(v.name)):
                entry["lens"] = {
                    "requests": r["global_requests"],
                    "conflicts": r["bank_conflict_passes"],
                    "simd": r["simd_efficiency"],
                    "occupancy": min(o["fraction"] for o in r["occupancy"].values()),
                }
            if sim and (r := sim["versions"].get(v.name)):
                entry["sim"] = {
                    "cycles": r["cycles"],
                    "sm_cycles": r["cycles"] * busy_sms(r),
                    "busy_sms": busy_sms(r),
                    "ipc": r["ipc"],
                    "occupancy": r["achieved_occupancy"],
                    "traffic": r["global_reads_past_l1"] + r["global_writes_past_l1"],
                    "l1": r["l1_hit_rate"],
                    "l2": r["l2_hit_rate"],
                    "conflicts": r["bank_conflict_cycles"],
                }
            for key, data in (("mac", metal), ("t4", t4k)):
                if data and (r := data["versions"].get(v.name)):
                    entry[key] = {"ms": r["median_ms"], "min": r["min_ms"], "max": r["max_ms"], "reps": r["reps"]}
            versions.append(entry)
        kernels.append(
            {
                "name": k.name,
                "title": k.title,
                "simSize": k.describe_size(sim["size"]) if sim else None,
                "macSize": k.describe_size(metal["size"]) if metal else None,
                "t4Size": k.describe_size(t4k["size"]) if t4k else None,
                "versions": versions,
            }
        )
    sources = {b: (results.load(b, "reduction") or {}).get("source") for b in ("lens", "sim", "metal")}
    sources["t4"] = (t4.load() or {}).get("source")
    agreement = json.loads(validate.PATH.read_text()) if validate.PATH.exists() else None
    return {"kernels": kernels, "sources": sources, "agreement": agreement, "roofline": roofline()}


# -- generated parts of the docs -------------------------------------------------------------------


def replace_block(text: str, name: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:begin -->\n).*?(<!-- {name}:end -->)", re.S)
    if not pattern.search(text):
        raise ValueError(f"no {name} block")
    return pattern.sub(lambda m: m[1] + body + m[2], text)


def version_diff(kernel: Kernel, index: int) -> str:
    folder = ROOT / "kernels" / kernel.name
    new = folder / f"{kernel.versions[index].name}.cu"
    if index == 0:
        return f"This is the starting point. The whole file:\n\n```cpp\n{new.read_text()}```\n"
    old = folder / f"{kernel.versions[index - 1].name}.cu"
    lines = difflib.unified_diff(
        old.read_text().splitlines(), new.read_text().splitlines(), old.name, new.name, lineterm="", n=2
    )
    return "```diff\n" + "\n".join(lines) + "\n```\n"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def observed_table(kernel: Kernel, index: int) -> str:
    """This version beside the previous one, with a tag on every row."""
    shown = kernel.versions[max(0, index - 1) : index + 1]
    rows = []

    def add(label: str, tag: str, data: dict | None, get) -> None:
        cells = []
        for v in shown:
            r = data["versions"].get(v.name) if data else None
            cells.append("not run" if r is None else get(r))
        rows.append(f"| {label} | {tag} | " + " | ".join(cells) + " |")

    lens, sim = results.load("lens", kernel.name), results.load("sim", kernel.name)
    metal, t4k = results.load("metal", kernel.name), t4.kernel(kernel.name)
    add("Global requests (32 B)", "MODELED", lens, lambda r: f"{r['global_requests']:,}")
    add("Bank-conflict passes", "MODELED", lens, lambda r: f"{r['bank_conflict_passes']:,}")
    add("SIMD efficiency", "MODELED", lens, lambda r: pct(r["simd_efficiency"]))
    add("Theoretical occupancy", "MODELED", lens, lambda r: pct(min(o["fraction"] for o in r["occupancy"].values())))
    add("Cycles", "SIMULATED", sim, lambda r: f"{r['cycles']:,}")
    add("Cycles × busy SMs", "SIMULATED", sim, lambda r: f"{r['cycles'] * busy_sms(r):,} ({busy_sms(r)} SMs)")
    add("IPC", "SIMULATED", sim, lambda r: f"{r['ipc']:.1f}")
    add("Achieved occupancy", "SIMULATED", sim, lambda r: pct(r["achieved_occupancy"]))
    add("Requests past the L1", "SIMULATED", sim,
        lambda r: f"{r['global_reads_past_l1'] + r['global_writes_past_l1']:,}")  # fmt: skip
    add("L1 / L2 hit rate", "SIMULATED", sim, lambda r: f"{pct(r['l1_hit_rate'])} / {pct(r['l2_hit_rate'])}")
    add("Bank-conflict cycles", "SIMULATED", sim, lambda r: f"{r['bank_conflict_cycles']:,}")
    add("Median time, Apple GPU", "MEASURED", metal, lambda r: f"{r['median_ms']:.3f} ms")
    add("Median time, T4", "MEASURED", t4k, lambda r: f"{r['median_ms']:.3f} ms")

    regs = ptxas.load()
    per_version = [regs[f"{kernel.name}/{v.name}"].values() for v in shown]
    used = [", ".join(f"{u['registers']} regs, {u['shared_bytes']:,} B" for u in uses) for uses in per_version]
    head = "| | Tag | " + " | ".join(f"`{v.name}`" for v in shown) + " |"
    notes = []
    if lens and sim:
        notes.append(
            f"MODELED by {lens['source']}; SIMULATED by {sim['source']}; both at {kernel.describe_size(sim['size'])}."
        )
    if metal:
        size = kernel.describe_size(metal["size"])
        notes.append(f"Apple GPU: {metal['source']} at {size}; only the naive and best versions are ported.")
    notes.append("T4: " + (f"{t4.load()['source']} at {kernel.describe_size(t4k['size'])}." if t4k else "not run yet."))
    notes.append("Registers and shared memory per kernel, from ptxas: " + " → ".join(used) + ".")
    return "\n".join([head, "|---|---|" + "---|" * len(shown), *rows, "", " ".join(notes), ""])


def update_docs() -> list[Path]:
    touched = []
    for k in KERNELS.values():
        for i, v in enumerate(k.versions):
            path = ROOT / "docs" / k.name / f"{v.name}.md"
            if path.exists():
                text = replace_block(path.read_text(), "diff", version_diff(k, i))
                path.write_text(replace_block(text, "results", observed_table(k, i)))
                touched.append(path)
    return touched


def agreement_table(data: dict) -> str:
    """Docs/VALIDATION.md: how often each quantity agrees, then the disagreements."""
    out = [f"MODELED by {data['sources']['lens']}. SIMULATED by {data['sources']['sim']}.", ""]
    out += [f"| Quantity | Agree within {data['threshold']:.0%} |", "|---|---|"]
    out += [f"| {k} | {a} of {n} |" for k, (a, n) in validate.summary(data).items()]
    out += [
        "",
        "Every disagreement:",
        "",
        "| Version | Quantity | MODELED | SIMULATED | Cause |",
        "|---|---|---|---|---|",
    ]
    for k, versions in data["kernels"].items():
        for v, rows in versions.items():
            for r in rows:
                if not r["agrees"]:
                    lens, sim = (f"{x:,.0f}" if x > 100 else f"{x:.3f}" for x in (r["lens"], r["sim"]))
                    out.append(f"| {k} {v.split('_')[0]} | {r['metric']} | {lens} | {sim} | {r['cause']} |")
    return "\n".join([*out, ""])


def final_tables() -> str:
    """FINAL.md: one table per kernel, a tag over every column."""
    out = []
    for k in KERNELS.values():
        lens, sim = results.load("lens", k.name), results.load("sim", k.name)
        metal, t4k = results.load("metal", k.name), t4.kernel(k.name)
        out += [
            f"### {k.title}",
            "",
            f"MODELED and SIMULATED at {k.describe_size(sim['size'])}; MEASURED at {k.describe_size(metal['size'])}.",
            "",
            "| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy "
            "| MEASURED Apple M4 | MEASURED T4 |",
            "|---|---|---|---|---|---|---|",
        ]
        for v in k.versions:
            a, b = lens["versions"][v.name], sim["versions"][v.name]
            mac = f"{metal['versions'][v.name]['median_ms']:.3f} ms" if v.name in metal["versions"] else "not ported"
            gpu = f"{t4k['versions'][v.name]['median_ms']:.3f} ms" if t4k and v.name in t4k["versions"] else "not run"
            out.append(
                f"| `{v.name}` | {a['global_requests']:,} | {a['bank_conflict_passes']:,} | {b['cycles']:,} "
                f"| {pct(b['achieved_occupancy'])} | {mac} | {gpu} |"
            )
        out.append("")
    return "\n".join(out)


def headline() -> str:
    """The README's opening table."""
    metal_source = (results.load("metal", "reduction") or {}).get("source", "not run")
    t4_source = (t4.load() or {}).get("source", "not run yet")
    rows = [
        f"| | Mac: {metal_source}<br>MEASURED, naive → best | T4: {t4_source}<br>MEASURED, naive → best |",
        "|---|---|---|",
    ]
    for k in KERNELS.values():
        cells = []
        for data in (results.load("metal", k.name), t4.kernel(k.name)):
            first, last = k.versions[0].name, k.versions[-1].name
            if data and {first, last} <= set(data["versions"]):
                a, b = (data["versions"][v]["median_ms"] for v in (first, last))
                cells.append(f"{a:.3f} → {b:.3f} ms ({a / b:.1f}×)")
            else:
                cells.append("not run")
        size = k.describe_size((results.load("metal", k.name) or {"size": 0})["size"])
        rows.append(f"| **{k.title}**, {size} | {cells[0]} | {cells[1]} |")
    return "\n".join(rows) + "\n"


def build() -> Path:
    data = validate.build()
    update_docs()
    validation = ROOT / "docs/VALIDATION.md"
    validation.write_text(replace_block(validation.read_text(), "agreement", agreement_table(data)))
    readme = ROOT / "README.md"
    if readme.exists():
        readme.write_text(replace_block(readme.read_text(), "headline", headline()))
    final = ROOT / "FINAL.md"
    if final.exists():
        final.write_text(replace_block(final.read_text(), "tables", final_tables()))
    template = (ROOT / "dashboard/template.html").read_text()
    payload = json.dumps(dashboard_data(), ensure_ascii=False).replace("</", "<\\/")
    out = ROOT / "dashboard/index.html"
    out.write_text(template.replace("/*DATA*/null", payload))
    return out
