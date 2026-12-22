"""Extract original and FOV moment evidence from the same model forward."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit.epic_protocol import CLE, SEEDS, digest, load_epic, seed_all, write_json
from models.optimize.epic_evidence import CROSS_KEYS, KEYS, MASK_KEYS, Evidence


def view(x, i):
    if i >= 4:
        x = x.transpose(-1,-2)
    if i & 1:
        x = x.flip((-1,))
    if i & 2:
        x = x.flip((-2,))
    return x


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--joint",action="store_true")
    cli.add_argument("--all-train-views",action="store_true")
    cli.add_argument("--geometry-train",action="store_true")
    cli.add_argument("--mask-controls",action="store_true")
    args=cli.parse_args()
    seed_all(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    base,path=load_epic(args.seed)
    if args.joint:
        keys=("mean",*CROSS_KEYS)
    elif args.geometry_train:
        keys=("mean","radial")
    elif args.mask_controls:
        keys=("mean",*MASK_KEYS)
    else:
        keys=KEYS
    model=Evidence(base,joint=args.joint).cuda().eval()
    if args.geometry_train:
        from audit.epic_perturb import image_transform
    else:
        image_transform=view
    train_count=24 if args.geometry_train else 8 if args.all_train_views else 4
    with torch.inference_mode():
        for split in ("test","val","train"):
            count=train_count if split=="train" else 8
            data=CLE(split)
            loader=DataLoader(data,batch_size=96,num_workers=3,pin_memory=True)
            chunks={}
            for x,_ in loader:
                x=x.cuda(non_blocking=True)
                viewed=[model(image_transform(x,i),keys) for i in range(count)]
                for key in viewed[0]:
                    block=torch.stack([d[key] for d in viewed],dim=1).cpu().numpy()
                    chunks.setdefault(key,[]).append(block)
            combined={k:np.concatenate(v) for k,v in chunks.items()}
            np.savez(args.out/f"{split}.npz",paths=data.names,labels=data.labels,**combined)
            print(args.seed,split,{k:v.shape for k,v in combined.items()},flush=True)
    write_json(args.out/"source.json",{"checkpoint":str(path),"sha256":digest(path),
                                     "train_views":train_count,"validation_and_test_views":8})


if __name__=="__main__":
    main()
