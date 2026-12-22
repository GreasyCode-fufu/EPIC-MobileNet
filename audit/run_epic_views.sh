#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
pid=$(cat runs/epic/perturb.pid)
while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid")" != Z* ]]; do sleep 5; done
"$py" -u -m audit.epic_views --out runs/epic/views
