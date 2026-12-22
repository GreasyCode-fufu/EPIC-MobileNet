"""Matched-seed CLE input, checkpoint, and metric protocol for EPIC."""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from evaluate import build_transform, compute_metrics, load_test_data
from models.optimize.mbv3_cle_r6 import mbv3_dce4m


DATA = Path(os.environ.get("EPIC_CLE_DATA", "/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1"))
WEIGHTS = Path(os.environ.get("EPIC_WEIGHTS_ROOT", str(DATA.parent.parent / "weights_cle_ac_v1_r6")))
CLASS_NAMES = ("Benign_lesions", "Malignant_lesions", "body_of_stomach_normal")
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
SEEDS = (42, 43, 44)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


class CLE(Dataset):
    def __init__(self, split, transform=None):
        self.root = DATA / split
        self.paths, self.labels = load_test_data(self.root, CLASS_NAMES)
        self.names = [str(Path(p).relative_to(self.root)) for p in self.paths]
        self.transform = transform or build_transform(224, MEAN, STD)
        expected = {"train": 2077, "val": 427, "test": 576}[split]
        if len(self.paths) != expected or len(set(self.labels)) != len(CLASS_NAMES):
            raise ValueError(f"Unexpected CLE {split} split")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB")), int(self.labels[i])


def load_epic(seed, device="cuda"):
    variant = "mbv3_fz16_dce4m"
    path = WEIGHTS / f"{variant}_seed{seed}" / variant / "model_best.pth"
    meta = json.loads(Path(f"experiment_data/run_meta/stage2_refit_seed{seed}.json").read_text())
    if meta["seed"] != seed or not all(Path(meta[f"data_path_{s}"]).resolve() == (DATA/s).resolve()
                                      for s in ("train","val")):
        raise ValueError("Archived EPIC checkpoint metadata differs from this protocol")
    model = mbv3_dce4m()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval(), path


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(y, p):
    result = compute_metrics(y, p.argmax(1), p, len(CLASS_NAMES), CLASS_NAMES)
    result["confusion_matrix"] = result["confusion_matrix"].tolist()
    return result


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)
