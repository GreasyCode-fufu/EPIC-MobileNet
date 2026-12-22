"""Match the historical CLE patient groups by image content."""
import csv
import os
from pathlib import Path

import numpy as np

from audit.epic_protocol import digest


MANIFEST = Path(os.environ.get(
    "EPIC_PATIENT_GROUPS",
    "/data/cle/auto/ZCode/Classification/experiments/cle_ac_v1_patient_groups.csv",
))


def assignment(data,split,allow_unmatched=False):
    with MANIFEST.open() as f:
        manifest={}
        for row in csv.DictReader(f):
            if row["split"]==split:
                manifest.setdefault(row["sha256"],set()).add(row["group_id"])
    result=[]
    for i,path in enumerate(data.paths):
        groups=manifest.get(digest(path),set())
        if not groups and allow_unmatched:
            result.append(f"unmatched-singleton-{split}-{i}")
            continue
        if len(groups)!=1:
            raise ValueError(f"Missing or ambiguous group in {split}")
        result.append(next(iter(groups)))
    return np.asarray(result)
