#!/usr/bin/env bash
# Runs inside the GPGPU-Sim container: build each requested version, simulate one launch of it, and
# leave the raw evidence (log, PTX, per-PTX-line stats) for kcoach to parse.
#
#   sim/run.sh <output-dir> <jobs> <kernel>/<version>:<size> ...
#
# -lineinfo is deliberately absent: nvcc 11.8 then emits `.loc ... inlined_at`, which GPGPU-Sim's
# PTX grammar (src/cuda-sim/ptx.y) rejects.
set -euo pipefail
out=$1 jobs=$2
shift 2
CONFIG=${CONFIG:-SM75_RTX2060}

set +u
source /opt/gpgpu-sim/setup > /dev/null
set -u
export CONFIG out

simulate() {
    local spec=$1 name size dir
    name=${spec%%:*} size=${spec##*:}
    dir=$out/${name//\//__}
    rm -rf "$dir" && mkdir -p "$dir" && cd "$dir"
    cp "$GPGPUSIM_ROOT/configs/tested-cfgs/$CONFIG/"* .
    # -cudart shared: GPGPU-Sim works by standing in for libcudart.so.
    nvcc -std=c++17 -O3 -arch=sm_75 -cudart shared "/work/kernels/$name.cu" -o app 2> build.txt
    local start=$SECONDS status=0
    ./app --size "$size" --reps 1 --warmup 0 > run.log 2>&1 || status=$?
    echo "{\"exit\": $status, \"wall_seconds\": $((SECONDS - start)), \"config\": \"$CONFIG\"}" > status.json
    rm -f app
    echo "$name size=$size exit=$status wall=$((SECONDS - start))s"
}
export -f simulate
printf '%s\0' "$@" | xargs -0 -P "$jobs" -I{} bash -c 'set -euo pipefail; simulate "$1"' _ {}
