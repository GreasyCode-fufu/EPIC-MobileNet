#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
jobs=()
for seed in 42 43 44; do
 "$py" -u -m audit.epic_bank --mask-controls --all-train-views --seed "$seed" --out "runs/epic/mask_bank/$seed" &
 jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
bash audit/run_epic_invariant.sh masks
