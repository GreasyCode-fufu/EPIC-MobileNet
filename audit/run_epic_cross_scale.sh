#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
jobs=()
for seed in 42 43 44; do
 "$py" -u -m audit.epic_bank --joint --seed "$seed" --out "runs/epic/cross_scale_bank/$seed" &
 jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
"$py" -u -m audit.epic_convex --joint --bank runs/epic/cross_scale_bank --out runs/epic/cross_scale
