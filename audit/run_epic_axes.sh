#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
out=runs/epic/axes
mkdir -p "$out"
pid=$(cat runs/epic/orbits.pid)
while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid")" != Z* ]]; do sleep 5; done
jobs=()
for seed in 42 43 44; do
 "$py" -u -m audit.epic_axis_head --seed "$seed" --out "$out" >"$out/$seed.log" 2>&1 &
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
fields=("method","test_views","penalty","consistency","lesion_multiplier","balance","anchoring")
for row in rows:
    key=tuple(row[x] for x in fields)
    groups.setdefault(key,[]).append(row["test"]["macro_f1"])
with (folder/"rank.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow((*fields,"macro_f1","seed42","seed43","seed44"))
    for key,v in sorted(groups.items(),key=lambda p:-mean(p[1])):
        w.writerow((*key,mean(v),*v))
PY
