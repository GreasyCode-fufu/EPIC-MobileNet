#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
pid=$(cat runs/epic/bank.pid)
while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid")" != Z* ]]; do sleep 5; done
for seed in 42 43 44; do test -s "runs/epic/bank/$seed/source.json"; done
"$py" -u -m audit.epic_convex --out runs/epic/convex
