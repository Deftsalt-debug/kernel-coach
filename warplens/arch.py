"""Published per-SM limits, used by the occupancy model.

Sources: the CUDA C++ Programming Guide (compute-capability tables) for warps, blocks, registers and
shared memory, cross-checked against the tested configs GPGPU-Sim ships
(configs/tested-cfgs/*/gpgpusim.config: -gpgpu_shader_core_pipeline, -gpgpu_shader_cta,
-gpgpu_shader_registers, -gpgpu_shmem_size).
"""

from dataclasses import dataclass

WARP = 32  # lanes per warp on every CUDA GPU
BANKS = 32  # shared-memory banks, each one 4-byte word wide
WORD = 4
SECTOR = 32  # bytes moved by the smallest L1/L2 request on Maxwell and later


@dataclass(frozen=True)
class Arch:
    name: str
    max_warps: int  # resident warps per SM
    max_blocks: int  # resident thread blocks per SM
    registers: int  # 32-bit registers per SM
    shared_bytes: int  # shared memory available to kernels per SM
    register_unit: int  # per-thread allocation granularity
    shared_unit: int  # shared-memory allocation granularity, bytes


ARCHES = {
    "sm_70": Arch("Volta", 64, 32, 65536, 96 * 1024, 8, 256),
    "sm_75": Arch("Turing", 32, 16, 65536, 64 * 1024, 8, 256),
}
