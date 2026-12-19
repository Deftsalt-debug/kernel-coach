"""Rebuild everything derived from results/: the dashboard, and the diff and tables inside the docs."""

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import evidence, results, storage, validate
from .backends import ptxas, t4
from .backends.lens import SIM_SMS
from .catalog import BUNDLED, KERNELS, RESULTS, ROOT, Kernel
from .lessons import read_lesson

# T4 model assumptions (see docs/RESULTS.md): 40 SMs x 64 float32 lanes x 2 (FMA) x 1.59 GHz boost, and 320 GB/s of
# GDDR6. Used for the roofline until the notebook has measured both ceilings.
T4_SPEC = {
    "tag": "MODELED",
    "source": "T4 model at 1.59 GHz and 320 GB/s",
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


INDEX = ROOT / "dashboard/index.html"


@dataclass(frozen=True)
class Snapshot:
    lens: dict[str, dict]
    sim: dict[str, dict]
    metal: dict[str, dict]
    mac_roof: dict
    t4: dict | None
    registers: dict
    agreement: dict

    @classmethod
    def load(cls) -> "Snapshot":
        lens = results.ladder_set("lens")
        sim = results.ladder_set("sim")
        metal = results.ladder_set("metal")
        roof = storage.read(RESULTS / "metal/ceilings.json")
        evidence.header(roof, "MEASURED")
        evidence.ceilings(roof)
        if roof["source"] != metal["reduction"]["source"]:
            raise ValueError("the Mac roofline and kernel measurements came from different devices")
        return cls(lens, sim, metal, roof, t4.load(), ptxas.load(), validate.compare(lens, sim))

    def gpu(self, name: str) -> dict | None:
        return self.t4["kernels"][name] if self.t4 else None


def busy_sms(record: dict) -> int:
    """How many SMs GPGPU-Sim could give work to: one block is the smallest unit."""
    return min(SIM_SMS, record["blocks"] // len(record["kernel_cycles"]))


def ceilings(data: dict) -> dict:
    return {
        "gflops": data["gflops"],
        "gbytes_per_s": max(data["triad_gbytes_per_s"], data["read_gbytes_per_s"]),
    }


def roofline(snapshot: Snapshot) -> dict:
    mac = snapshot.mac_roof
    points = []
    roofs = [{"name": "Mac", "tag": mac["tag"], "source": mac["source"], **ceilings(mac)}]
    t4_data = snapshot.t4
    roofs.append(
        {"name": "T4", "tag": "MEASURED", "source": t4_data["source"], **ceilings(t4_data["ceilings"])}
        if t4_data
        else {"name": "T4", **T4_SPEC}
    )
    for name, bytes_for in COMPULSORY_BYTES.items():
        for machine, data in (("Mac", snapshot.metal[name]), ("T4", snapshot.gpu(name))):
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


def dashboard_data(snapshot: Snapshot) -> dict:
    kernels = []
    for k in KERNELS.values():
        lens, sim = snapshot.lens[k.name], snapshot.sim[k.name]
        metal, t4k = snapshot.metal[k.name], snapshot.gpu(k.name)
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
    sources = {
        **snapshot.agreement["sources"],
        "metal": snapshot.mac_roof["source"],
        "t4": snapshot.t4["source"] if snapshot.t4 else None,
    }
    return {"kernels": kernels, "sources": sources, "agreement": snapshot.agreement, "roofline": roofline(snapshot)}


# -- generated parts of the docs -------------------------------------------------------------------


def replace_block(text: str, name: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:begin -->\n).*?(<!-- {name}:end -->)", re.S)
    if any(text.count(f"<!-- {name}:{edge} -->") != 1 for edge in ("begin", "end")) or not pattern.search(text):
        raise ValueError(f"expected a single {name} block")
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


def observed_table(kernel: Kernel, index: int, snapshot: Snapshot) -> str:
    """This version beside the previous one, with a tag on every row."""
    shown = kernel.versions[max(0, index - 1) : index + 1]
    rows = []

    def add(label: str, tag: str, data: dict | None, get) -> None:
        cells = []
        for v in shown:
            r = data["versions"].get(v.name) if data else None
            cells.append("not run" if r is None else get(r))
        rows.append(f"| {label} | {tag} | " + " | ".join(cells) + " |")

    lens, sim = snapshot.lens[kernel.name], snapshot.sim[kernel.name]
    metal, t4k = snapshot.metal[kernel.name], snapshot.gpu(kernel.name)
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

    regs = snapshot.registers
    per_version = [regs[f"{kernel.name}/{v.name}"].values() for v in shown]
    used = [", ".join(f"{u['registers']} regs, {u['shared_bytes']:,} B" for u in uses) for uses in per_version]
    head = "| | Tag | " + " | ".join(f"`{v.name}`" for v in shown) + " |"
    notes = [
        f"MODELED by {lens['source']} and SIMULATED by {sim['source']} at {kernel.describe_size(sim['size'])}.",
        f"{metal['source']} measurements cover the first and last steps at {kernel.describe_size(metal['size'])}.",
        f"{snapshot.t4['source']} ran at {kernel.describe_size(t4k['size'])}." if snapshot.t4 and t4k else "No T4 run.",
        "Register and shared-memory use from ptxas was " + " → ".join(used) + ".",
    ]
    return "\n".join([head, "|---|---|" + "---|" * len(shown), *rows, "", " ".join(notes), ""])


def lessons(snapshot: Snapshot) -> dict[Path, str]:
    rendered = {}
    for k in KERNELS.values():
        for i, v in enumerate(k.versions):
            path = ROOT / "docs" / k.name / f"{v.name}.md"
            text = replace_block(path.read_text(encoding="utf-8"), "diff", version_diff(k, i))
            rendered[path] = replace_block(text, "results", observed_table(k, i, snapshot))
    return rendered


def agreement_table(data: dict) -> str:
    """Docs/VALIDATION.md: how often each quantity agrees, then the disagreements."""
    out = [f"Warp Lens ({data['sources']['lens']}) and {data['sources']['sim']} use the same problem sizes.", ""]
    out += [f"| Quantity | Agree within {data['threshold']:.0%} |", "|---|---|"]
    out += [f"| {k} | {a} of {n} |" for k, (a, n) in validate.summary(data).items()]
    out += [
        "",
        "The table lists every disagreement outside that tolerance.",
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


def final_tables(snapshot: Snapshot) -> str:
    """RESULTS.md: one table per kernel, a tag over every column."""
    out = []
    for k in KERNELS.values():
        lens, sim = snapshot.lens[k.name], snapshot.sim[k.name]
        metal, t4k = snapshot.metal[k.name], snapshot.gpu(k.name)
        out += [
            f"### {k.title}",
            "",
            f"Warp Lens and GPGPU-Sim used {k.describe_size(sim['size'])}. "
            f"The Mac used {k.describe_size(metal['size'])}."
            + (f" The T4 used {k.describe_size(t4k['size'])}." if t4k else ""),
            "",
            "| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy "
            "| MEASURED Mac | MEASURED T4 |",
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


def time_change(data: dict, kernel: Kernel) -> str:
    """Always compare the endpoints, including regressions and ties."""
    first, last = kernel.versions[0].name, kernel.versions[-1].name
    a, b = (data["versions"][v]["median_ms"] for v in (first, last))
    ratio = a / b
    change = (b - a) / a
    direction = "same median" if a == b else f"{abs(change):.1%} {'less' if b < a else 'more'} time"
    return f"{a:.3f} → {b:.3f} ms ({ratio:.2f}×, {direction})"


def headline(snapshot: Snapshot) -> str:
    source = snapshot.mac_roof["source"]
    rows = [
        f"Median time on {source}, from the first version to the last. The ratio is first divided by last.",
        "",
        "| Kernel | Mac input | Measured on Mac |" + (" T4 input | Measured on T4 |" if snapshot.t4 else ""),
        "|---|---|---|" + ("---|---|" if snapshot.t4 else ""),
    ]
    for k in KERNELS.values():
        mac = snapshot.metal[k.name]
        line = f"| **{k.title}** | {k.describe_size(mac['size'])} | {time_change(mac, k)} |"
        gpu = snapshot.gpu(k.name)
        if gpu:
            line += f" {k.describe_size(gpu['size'])} | {time_change(gpu, k)} |"
        rows.append(line)
    if not snapshot.t4:
        rows.extend(["", "No T4 hardware run is recorded. The dashed T4 roofline uses published specifications."])
    return "\n".join(rows) + "\n"


def dashboard(snapshot: Snapshot, pages: dict[Path, str] | None = None) -> str:
    folder = INDEX.parent
    template = (folder / "template.html").read_text(encoding="utf-8")
    for marker, assets in (
        ("/*STYLE*/", ("style.css",)),
        ("/*SCRIPT*/", ("diagrams.js", "analysis.js", "report.js")),
    ):
        if template.count(marker) != 1:
            raise ValueError(f"expected a single marker for {marker}")
        template = template.replace(marker, "\n".join((folder / asset).read_text(encoding="utf-8") for asset in assets))
    content = dashboard_data(snapshot)
    pages = pages if pages is not None else lessons(snapshot)
    for kernel in content["kernels"]:
        for step in kernel["versions"]:
            path = ROOT / "docs" / kernel["name"] / f"{step['name']}.md"
            step["lesson"] = read_lesson(pages[path])
    data = json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # A source label can never close the script element.
    payload = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    if template.count("/*DATA*/null") != 1:
        raise ValueError("expected a single dashboard data marker")
    return template.replace("/*DATA*/null", payload)


def render() -> dict[Path, str]:
    """Resolve and check every input before replacing the first output."""
    snapshot = Snapshot.load()
    output = lessons(snapshot)
    output[validate.PATH] = storage.encode(snapshot.agreement)
    for name, marker, body in (
        ("docs/VALIDATION.md", "agreement", agreement_table(snapshot.agreement)),
        ("README.md", "headline", headline(snapshot)),
        ("docs/RESULTS.md", "tables", final_tables(snapshot)),
    ):
        page = ROOT / name
        output[page] = replace_block(page.read_text(encoding="utf-8"), marker, body)
    output[INDEX] = dashboard(snapshot, output)
    return output


def changed(files: dict[Path, str]) -> list[Path]:
    return [p for p, text in files.items() if not p.exists() or p.read_bytes() != text.encode("utf-8")]


def stale() -> list[str]:
    return [str(path.relative_to(ROOT)) for path in changed(render())]


def build() -> Path:
    if BUNDLED:
        raise ValueError("rebuild generated files in a source checkout")
    output = render()
    paths = changed(output)
    if any(path.is_symlink() for path in paths):
        raise ValueError("refusing to replace a linked report file")
    for path in paths:
        storage.write(path, output[path])
    return INDEX
