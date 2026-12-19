#!/usr/bin/env bash
# Rehearse cloud/run_t4.py with GPGPU-Sim standing in for the GPU: same build, parsing and fallback
# paths as on Kaggle. The output goes to build/, never to results/, because it is not a measurement.
set -eo pipefail
source /opt/gpgpu-sim/setup > /dev/null
mkdir -p /work/build/t4-rehearsal && cd /work/build/t4-rehearsal
cp "$GPGPUSIM_ROOT/configs/tested-cfgs/SM75_RTX2060/"* .
python3 /work/cloud/run_t4.py --any-gpu --reps 1 --size 64 --jobs 3 \
    --build-flags "-cudart shared" --out /work/build/t4-rehearsal/t4.json
