#!/usr/bin/env bash
# Compile every .cu for sm_75 (Turing: T4, RTX 2060) and keep ptxas' resource report for each.
# Runs inside any CUDA container, or on a machine with nvcc. No GPU is needed.
#
#   scripts/nvcc_build.sh <output-dir> [jobs] [extra nvcc flags...]
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?output directory}
jobs=${2:-2}
shift; [ $# -gt 0 ] && shift
extra="$*"
mkdir -p "$out"

build_one() {
    local src=$1 out=$2 extra=$3 name
    name=$(basename "$(dirname "$src")")__$(basename "$src" .cu)
    name=${name#kernels__}
    # $extra is deliberately unquoted: it is a list of flags.
    if nvcc -std=c++17 -O3 -arch=sm_75 --resource-usage $extra "$src" -o "$out/$name" 2> "$out/$name.ptxas.txt"; then
        if grep -i 'warning' "$out/$name.ptxas.txt"; then echo "WARN $src"; fi
        echo "ok   $src"
    else
        echo "FAIL $src"; cat "$out/$name.ptxas.txt"; return 1
    fi
}
export -f build_one
find kernels -name '*.cu' -print0 | sort -z | xargs -0 -P "$jobs" -I{} bash -c 'build_one "$1" "$2" "$3"' _ {} "$out" "$extra"
