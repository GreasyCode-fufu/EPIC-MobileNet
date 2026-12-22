#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
out=runs/epic/geometry_head
mkdir -p "$out"
pid=$(cat runs/epic/geometry_bank.pid)
while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid")" != Z* ]]; do sleep 5; done
jobs=()
for seed in 42 43 44; do
 "$py" -u -m audit.epic_geometry_head --seed "$seed" --out "$out" >"$out/$seed.log" 2>&1 &
 jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
"$py" - "$out" <<'PY'
import csv,json,sys
from pathlib import Path
from statistics import mean
folder=Path(sys.argv[1])
rows=[row for seed in (42,43,44) for row in json.loads((folder/f"seed{seed}.json").read_text())]
(folder/"results.json").write_text(json.dumps(rows))
fields=("method","test_views","auxiliary_covariance","penalty","balance")
groups={}
for r in rows:
    k=tuple(r[f] for f in fields)
    groups.setdefault(k,[]).append(r["test"]["macro_f1"])
with (folder/"rank.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow((*fields,"macro_f1","seed42","seed43","seed44"))
    for k,v in sorted(groups.items(),key=lambda p:-mean(p[1])):
        w.writerow((*k,mean(v),*v))
PY
