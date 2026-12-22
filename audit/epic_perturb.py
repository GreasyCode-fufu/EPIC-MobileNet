"""Probe geometric and photometric stability of an EPIC checkpoint on CLE."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from audit.epic_bank import view
from audit.epic_protocol import CLE, MEAN, SEEDS, STD, digest, load_epic,seed_all,write_json


PLANS = (
    ("d4",0.),("d4",1.),("d4",2.),("d4",3.),("d4",4.),("d4",5.),("d4",6.),("d4",7.),
    ("scale",.94),("scale",1.06),("scale",.89),("scale",1.12),
    ("shift_x",.035),("shift_x",-.035),("shift_y",.035),("shift_y",-.035),
    ("gamma",.83),("gamma",1.19),("contrast",-.18),("contrast",.18),
    ("scale_flip",.94),("scale_flip",1.06),("gamma_flip",.83),("gamma_flip",1.19),
)


def image_transform(x,number):
    tag,value=PLANS[number]
    if tag=="d4":
        return view(x,int(value))
    means=x.new_tensor(MEAN).view(1,3,1,1)
    scales=x.new_tensor(STD).view(1,3,1,1)
    u=x*scales+means
    operation=tag.removesuffix("_flip")
    if operation in ("scale","shift_x","shift_y"):
        diagonal=value if operation=="scale" else 1.
        tx=value if operation=="shift_x" else 0.
        ty=value if operation=="shift_y" else 0.
        aff=x.new_tensor(((diagonal,0.,tx),(0.,diagonal,ty))).expand(len(x),2,3)
        grid=F.affine_grid(aff,x.shape,align_corners=False)
        u=F.grid_sample(u,grid,align_corners=False)
    elif operation=="gamma":
        u=u.clamp(0.,1.).pow(value)
    else:
        smooth=F.avg_pool2d(u,9,1,4,count_include_pad=False)
        u=(u+value*(u-smooth)*(u.mean(1,keepdim=True)/.05).clamp(0.,1.)).clamp(0.,1.)
    if tag.endswith("_flip"):
        u=u.flip((-1,))
    return (u-means)/scales


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    seed_all(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    model,ckpt=load_epic(args.seed)
    with torch.inference_mode():
        for split in ("val","test"):
            data=CLE(split)
            d=DataLoader(data,batch_size=96,num_workers=2,pin_memory=True)
            rows=[]
            for x,_ in d:
                x=x.cuda(non_blocking=True)
                row=torch.stack([model(image_transform(x,i)).float() for i in range(len(PLANS))],1)
                rows.append(row.cpu().numpy())
            arr=np.concatenate(rows)
            np.savez(args.out/f"{split}.npz",paths=data.names,labels=data.labels,logits=arr)
            print(args.seed,split,arr.shape,flush=True)
    write_json(args.out/"source.json",{"views":PLANS,"weights":str(ckpt),"sha256":digest(ckpt)})


if __name__=="__main__":
    main()
