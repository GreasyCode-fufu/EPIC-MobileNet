"""Run with Python 3.9+ from any directory. Checks released artifacts and paired metrics."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent

def rows(file):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def check(value, expected, tolerance=0.00000051):
    if abs(value - expected) <= tolerance:
        return
    raise ValueError((value, expected))

def series(data, key, value, field="macro_f1", n=5, **filters):
    subset = [r for r in data if r[key] == value and all(r[k] == v for k, v in filters.items())]
    values = {int(r["seed"]): float(r[field]) for r in subset}
    if len(subset) != n or sorted(values) != list(range(42, 42+n)):
        raise ValueError((value, sorted(values), len(subset)))
    return [values[k] for k in sorted(values)]

def report(label, values, expected):
    m = mean(values)
    check(m, expected)
    print(f"{label} (n={len(values)}): {m*100:.4f}%")

for file in rows("manifest.csv"):
    p = ROOT / file["file"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != file["sha256"]:
        raise ValueError(f"Release file mismatch: {p}")
print("Release checksums OK")
base = rows("formal/verified.csv")
extra = rows("supplement/metrics.csv")
if len(base) != 40 or len(extra) != 30:
    raise ValueError("Incomplete primary or supplement tables")
full = series(base, "method", "full(校准combo)")
report("Historical-seed replay H", full[:3], .98385413)
report("H", full, .98298919)
for label, control, treated, expected in [
    ("Native", "eta0_native", "eta3.2_native", .01462076),
    ("D4", "C", "D", .01596329),
]:
    a, b = [series(extra, "config", c) for c in (control, treated)]
    gains = [v-u for u, v in zip(a,b)]
    if min(gains) <= 0:
        raise ValueError("Nonpositive consistency effect")
    check(mean(gains), expected)
    print(f"{label} consistency gain: {mean(gains)*100:+.4f} pp")
report("D calibrated", series(extra, "config", "eta3.2_d4_calibrated"), .98366770)
dis = rows("supplement/disagreement_summary.csv")
for name, target in [("eta0_disagreement", .09340278), ("eta3.2_disagreement", .04861111)]:
    report(name, [float(r[name]) for r in dis], target)
recipe = json.loads((ROOT.parent/"experiment_data/followup/selected/recipe.json").read_text(encoding="utf-8"))
check(mean(full[:3]), recipe["macro_f1"])
for seed, spec in recipe["seeds"].items():
    for h in spec["heads"]:
        if hashlib.sha256((ROOT.parent/h["head"]).read_bytes()).hexdigest() != h["head_sha256"]:
            raise ValueError(h["head"])
print("Original six head hashes OK")

