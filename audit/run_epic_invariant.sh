#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
out=runs/epic/invariant
args=()
if [[ "$#" -gt 0 && "$1" == expanded ]]; then
 out=runs/epic/invariant_expanded
 args+=(--expanded --bank runs/epic/orbit_bank)
elif [[ "$#" -gt 0 && "$1" == masks ]]; then
 out=runs/epic/mask_heads
 args+=(--mask-controls --bank runs/epic/mask_bank)
fi
mkdir -p "$out"
jobs=()
for seed in 42 43 44; do
 "$py" -u -m audit.epic_invariant_head --seed "$seed" --out "$out" "${args[@]}" >"$out/$seed.log" 2>&1 &
 jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
"$py" - "$out" <<'PY'
import csv, json, sys
from pathlib import Path
from statistics import mean
folder=Path(sys.argv[1])
rows=[row for seed in (42,43,44) for row in json.loads((folder/f"seed{seed}.json").read_text())]
(folder/"results.json").write_text(json.dumps(rows))
groups={}
for row in rows:
    key=tuple(row[x] for x in ("method","test_views","penalty","consistency","anchoring"))
    groups.setdefault(key,[]).append(row["test"]["macro_f1"])
with (folder/"rank.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("mode","eval_views","regularization","consistency","anchoring","macro_f1","seed42","seed43","seed44"))
    for key,v in sorted(groups.items(),key=lambda p:-mean(p[1])):
        w.writerow((*key,mean(v),*v))
PY
