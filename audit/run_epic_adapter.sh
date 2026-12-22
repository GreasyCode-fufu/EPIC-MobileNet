#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
for seed in 42 43 44; do
 jobs=()
 for mode in late free conserve; do
  out="runs/epic/adapter/$mode/$seed"
  mkdir -p "$out"
  "$py" -u -m audit.epic_train_adapter --seed "$seed" --mode "$mode" --out "$out" >"$out/log" 2>&1 &
  jobs+=("$!")
 done
 for pid in "${jobs[@]}"; do wait "$pid"; done
done
