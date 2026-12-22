"""Fit a closed-form EPIC discriminant under orbit covariance shrinkage."""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from audit.epic_convex import GROUPS,design,metrics,transform
from audit.epic_protocol import SEEDS,write_json


def statistics(x,y):
    summary=x.mean(1)
    groups=np.stack([summary[y==c].mean(0) for c in range(3)])
    within=summary-groups[y]
    conditional=within.T@within/len(y)
    deviations=(x-summary[:,None]).reshape(-1,x.shape[-1])
    nuisance=deviations.T@deviations/len(deviations)
    return groups,conditional,nuisance


def fit(means,within,nuisance,shrink,variance,prior):
    diagonal=within.diagonal()+variance*nuisance.diagonal()
    matrix=(1.-shrink)*(within+variance*nuisance)+shrink*np.diag(diagonal)
    scale=max(diagonal.mean(),1e-9)
    matrix.flat[::len(matrix)+1]+=.15*scale
    weights=cho_solve(cho_factor(matrix,lower=True),means.T)
    bias=-.5*np.sum(weights*means.T,axis=0)+prior
    return weights,bias


def temperature(z,y):
    idx=np.arange(len(y))
    z=z-z.mean(1,keepdims=True)
    def loss(t):
        p=softmax(z*np.exp(t),axis=1)
        return -np.log(p[idx,y].clip(1e-12)).mean()+.002*t*t
    return float(np.exp(minimize_scalar(loss,bounds=(-8.,2.),method="bounded").x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    for split in ("train","val","test"):
        root=Path("runs/epic/orbit_bank")/str(a.seed)/f"{split}.npz"
        with np.load(root) as f:
            data[split]={k:f[k] for k in ("mean","radial","labels")}
    t=data["train"]
    results=[]
    for method,keys in (("hard",("mean",)),("mean_radial",("mean","radial"))):
        raw=np.concatenate([t[k] for k in keys],2).astype(np.float64)
        center=raw.mean((0,1))
        scale=raw.std((0,1)).clip(.02)
        x=transform(raw.reshape(-1,raw.shape[-1]),center,scale).reshape(raw.shape)
        params=statistics(x,t["labels"])
        ready={}
        for split in ("val","test"):
            for group,ids in GROUPS.items():
                b=data[split]
                ready[split,group]=(transform(design(b,keys,ids),center,scale),b["labels"])
        for shrink,variance,prior_weight in itertools.product((.15,.50,.85),(.0,.75,3.,9.),(0.,.5)):
            prior=prior_weight*np.log(np.bincount(t["labels"])/len(t["labels"]))
            w,b=fit(*params,shrink,variance,prior)
            for group in GROUPS:
                val_features,y=ready["val",group]
                tscale=temperature(val_features@w+b,y)
                check=a.out/f"{a.seed}_{method}_{group}_{shrink:g}_{variance:g}_{prior_weight:g}.npz"
                np.savez_compressed(check,center=center,scale=scale,weights=w*tscale,bias=b*tscale)
                row={"seed":a.seed,"method":method,"train_views":f"fisher_{variance:g}",
                     "test_views":group,"anchoring":0.,"balance":prior_weight,"penalty":shrink,
                     "keys":keys,"head":str(check),"orbit_variance":variance,"temperature_scale":tscale}
                for split in ("val","test"):
                    matrix,y=ready[split,group]
                    row[split]=metrics(y,softmax((matrix@w+b)*tscale,axis=1))
                results.append(row)
        print(a.seed,method,flush=True)
    write_json(a.out/f"seed{a.seed}.json",results)


if __name__=="__main__":
    main()
