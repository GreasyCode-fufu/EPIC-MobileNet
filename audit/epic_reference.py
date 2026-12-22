"""Replay the existing EPIC-MobileNet head directly on the original CLE images."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit.epic_protocol import CLE, CLASS_NAMES, DATA, SEEDS, digest, load_epic, score, seed_all, write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    seed_all(args.seed)
    model, path = load_epic(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        d = CLE(split)
        loader = DataLoader(d, batch_size=64, num_workers=2, pin_memory=True)
        with torch.inference_mode():
            p = np.concatenate([model(x.cuda(non_blocking=True)).softmax(1).cpu().numpy() for x,_ in loader])
        if split == "test":
            with Path("experiment_data/cle_main_results.csv").open() as f:
                row = next(r for r in csv.DictReader(f)
                           if r["registry"] == "mbv3_fz16_dce4m" and r["seed"] == str(args.seed))
            if abs(float(row["Macro-F1"]) - score(d.labels,p)["macro_f1"]*100) > .0051:
                raise ValueError(f"Historical baseline differs for seed {args.seed}")
        with (args.out / f"{split}.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("image", "target", "prediction", *CLASS_NAMES))
            for name, y, q in zip(d.names,d.labels,p,strict=True):
                w.writerow((name,CLASS_NAMES[y],CLASS_NAMES[q.argmax()],*q))
        np.savez_compressed(args.out / f"{split}.npz", paths=d.names, labels=d.labels, probabilities=p)
        row = score(d.labels,p)
        write_json(args.out / f"{split}_metrics.json",row)
        print(args.seed,split,row["macro_f1"],flush=True)
    write_json(args.out / "source.json",{"seed":args.seed,"weights":str(path),"sha256":digest(path),"data":str(DATA)})


if __name__ == "__main__":
    main()
