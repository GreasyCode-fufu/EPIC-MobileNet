"""Compare patient-balanced and class-balanced supervised orbit consistency."""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.special import softmax

from audit.epic_convex import GROUPS,design,metrics,transform
from audit.epic_groups import assignment
from audit.epic_invariant_head import fit
from audit.epic_protocol import CLE,SEEDS,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=CLE("train")
    groups=assignment(d,"train",allow_unmatched=True)
    missing=sum(x.startswith("unmatched-singleton-") for x in groups)
    if missing!=1:
        raise ValueError(f"Expected one CLE train hash difference, got {missing}")
    print(a.seed,"unmatched train images treated as singletons",missing,flush=True)
    _,code=np.unique(groups,return_inverse=True)
    size=np.bincount(code)[code]
    classes=np.bincount(d.labels)[d.labels]
    root=Path("runs/epic/orbit_bank")/str(a.seed)
    feats={}
    for sp in ("train","val","test"):
        with np.load(root/f"{sp}.npz") as f:
            feats[sp]={k:f[k] for k in ("mean","radial","original","labels","paths")}
    train=feats["train"]
    if not np.array_equal(train["paths"],d.names):
        raise ValueError("Patient group features differ in CLE case order")
    rows=[]
    for method,keys in (("hard",("mean",)),("mean_radial",("mean","radial"))):
        images=np.concatenate([train[k] for k in keys],2).astype(np.float64)
        center=images.mean((0,1))
        scale=images.std((0,1)).clip(.02)
        x=transform(images.reshape(-1,images.shape[-1]),center,scale).reshape(images.shape)
        fixed={}
        for split in ("val","test"):
            for label,ids in GROUPS.items():
                matrix=transform(design(feats[split],keys,ids),center,scale)
                fixed[split,label]=(matrix,feats[split]["labels"])
        for cluster,balance,cons,reg in itertools.product((0.,.5,1.),(0.,.55),(1.6,3.2,6.4),(.003,.009)):
            case=size.astype(float)**-cluster*classes.astype(float)**-balance
            w,b=fit(x,train["original"],d.labels,reg,cons,0.,case_weights=case)
            name=a.out/f"{a.seed}_{method}_{cluster:g}_{balance:g}_{cons:g}_{reg:g}.npz"
            np.savez_compressed(name,center=center,scale=scale,weights=w,bias=b)
            for group in GROUPS:
                candidate={"seed":a.seed,"method":method,"train_views":f"groups_{cluster:g}_{cons:g}",
                           "test_views":group,"anchoring":0.,"balance":balance,"penalty":reg,
                           "keys":keys,"head":str(name),"patient_power":cluster,"consistency":cons}
                for split in ("val","test"):
                    mat,y=fixed[split,group]
                    candidate[split]=metrics(y,softmax(mat@w+b,axis=1))
                rows.append(candidate)
        print(a.seed,method,len(np.unique(groups)),flush=True)
    write_json(a.out/f"seed{a.seed}.json",rows)


if __name__=="__main__":
    main()
