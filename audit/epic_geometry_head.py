"""Balance orientation, scale, translation, and exposure consistency in a convex EPIC head."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from audit.epic_convex import GROUPS,design,metrics,transform
from audit.epic_invariant_head import fit
from audit.epic_protocol import SEEDS,write_json


AUXILIARY={"scale":(8,9,10,11,20,21),"shift":(12,13,14,15),"photo":(16,17,18,19,22,23)}


def cov(x,ids):
    images=x[:,(0,*ids)]
    delta=images-images.mean(1,keepdims=True)
    flat=delta.reshape(-1,x.shape[-1])
    return flat.T@flat/len(flat)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    folder=Path("runs/epic/geometry_bank")/str(a.seed)
    data={}
    for split in ("train","val","test"):
        with np.load(folder/f"{split}.npz") as z:
            data[split]={k:z[k] for k in ("mean","radial","original","labels")}
    training=data["train"]
    results=[]
    for kind,keys in (("hard",("mean",)),("mean_radial",("mean","radial"))):
        raw=np.concatenate([training[k] for k in keys],2)
        baseline=raw[:,:8].astype(np.float64)
        center=baseline.mean((0,1))
        scale=baseline.std((0,1)).clip(.02)
        x=transform(raw.reshape(-1,raw.shape[-1]).astype(np.float64),center,scale).reshape(raw.shape)
        matrices={k:cov(x,v) for k,v in AUXILIARY.items()}
        sources={"none":None,**matrices,"geometry":.5*(matrices["scale"]+matrices["shift"]),
                 "all":sum(matrices.values())/3.}
        ready={}
        for split in ("val","test"):
            for group,ids in GROUPS.items():
                source=data[split]
                ready[split,group]=(transform(design(source,keys,ids),center,scale),source["labels"])
        for mode,extra in sources.items():
            for reg in (.002,.004,.009):
                for strength in ((1.6,3.2,6.4) if mode=="none" else (.8,3.2,6.4)):
                    w,b=fit(x[:,:8],training["original"][:,:8],training["labels"],reg,strength,0.,extra)
                    head=a.out/f"{a.seed}_{kind}_{mode}_{reg:g}_{strength:g}.npz"
                    np.savez_compressed(head,center=center,scale=scale,weights=w,bias=b)
                    for group in GROUPS:
                        row={"seed":a.seed,"method":kind,"train_views":f"d4_{mode}_consistency",
                             "test_views":group,"anchoring":0.,"balance":strength,"penalty":reg,
                             "keys":keys,"head":str(head),"auxiliary_covariance":mode}
                        for split in ("val","test"):
                            features,y=ready[split,group]
                            row[split]=metrics(y,softmax(features@w+b,axis=1))
                        results.append(row)
                print(a.seed,kind,mode,reg,flush=True)
    write_json(a.out/f"seed{a.seed}.json",results)


if __name__=="__main__":
    main()
