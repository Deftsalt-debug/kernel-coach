"""The five ladders: version order, human titles and the problem sizes each backend uses."""

from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
BUNDLED = (PACKAGE / "snapshot/results").is_dir()
ROOT = PACKAGE / "snapshot" if BUNDLED else PACKAGE.parent
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Version:
    name: str
    title: str


@dataclass(frozen=True)
class Kernel:
    name: str
    title: str
    size_label: str  # what `size` means, as a format string
    sim_size: int  # GPGPU-Sim and Warp Lens use the same size, so they can be compared
    versions: tuple[Version, ...]

    def check_size(self, size: int) -> None:
        # Device offsets are signed int. Tiling can round the requested extent up.
        limit = {"sgemm": 46336, "transpose": 46336, "softmax": 4194296}.get(self.name, 2147479552)
        if not 0 < size <= limit:
            raise ValueError(f"{self.name}: size must be between 1 and {limit} for 32-bit indexing")

    def describe_size(self, size: int) -> str:
        label = self.size_label.format(n=size)
        if size == 1:
            return label.replace("1 bytes", "1 byte").replace("1 floats", "1 float").replace("1 rows", "1 row")
        return label


def _kernel(name, title, size_label, sim_size, **versions) -> Kernel:
    return Kernel(name, title, size_label, sim_size, tuple(Version(k, v) for k, v in versions.items()))


KERNELS = {
    k.name: k
    for k in (
        _kernel(
            "reduction", "Reduction", "{n:,} floats", 1 << 20,
            v1_naive_atomic="Naive atomics",
            v2_shared_tree="Shared-memory tree",
            v3_sequential_addressing="Sequential addressing",
            v4_warp_shuffle="Warp shuffle",
            v5_multi_element="Many elements per thread",
        ),
        _kernel(
            "transpose", "Matrix transpose", "{n} × {n} floats", 1024,
            v1_naive="Naive",
            v2_shared_tile="Shared tile",
            v3_padded_tile="Padded tile",
        ),
        _kernel(
            "sgemm", "SGEMM", "{n} × {n} matrices", 256,
            v1_naive="Naive",
            v2_coalesced="Coalesced",
            v3_shared_tiling="Shared tiling",
            v4_register_1d="1D register blocking",
            v5_register_2d="2D register blocking",
            v6_float4="float4 loads",
        ),
        _kernel(
            "softmax", "Softmax", "{n} rows × 512", 1024,
            v1_three_pass="Three passes",
            v2_online_fused="Fused online",
            v3_warp_per_row="Warp per row",
        ),
        _kernel(
            "histogram", "Histogram", "{n:,} bytes, 256 bins", 1 << 20,
            v1_global_atomics="Global atomics",
            v2_shared_private="Shared private copy",
            v3_per_warp="Per-warp copies",
        ),
    )
}  # fmt: skip
