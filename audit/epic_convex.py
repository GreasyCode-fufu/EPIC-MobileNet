"""Fit convex residual corrections on frozen field-of-view descriptors."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from audit.epic_protocol import SEEDS, score, write_json


SCHEMES = {
    "hard": ("mean",), "soft": ("soft",), "gap": ("gap",),
    "mean_roughness": ("mean", "roughness"),
    "mean_dispersion": ("mean", "dispersion"),
    "mean_radial": ("mean", "radial"),
    "soft_texture": ("soft", "dispersion", "roughness"),
}
GROUPS = {"native": (0,), "flips": (0,1,2,3), "d4": tuple(range(8))}


def design(data, keys, views):
    selected = [data[k][:,views].mean(1,dtype=np.float64) for k in keys]
    return np.concatenate(selected, axis=1)


def fit(x,z,y,regularization,balance):
    width=x.shape[1]
    weights=np.bincount(y)[y].astype(np.float64)**-balance
    weights/=weights.sum()
    indicator=np.eye(3)[y]
    def objective(params):
        w,b=params[:-3].reshape(width,3),params[-3:]
        logits=z+x@w+b
        logp=logits-logsumexp(logits,axis=1,keepdims=True)
        residual=(np.exp(logp)-indicator)*weights[:,None]
        f=-np.sum(weights*logp[np.arange(len(y)),y])
        f+=.5*regularization*np.sum(w*w)+.02*np.sum(b*b)
        return f,np.r_[(x.T@residual+regularization*w).ravel(),residual.sum(0)+.04*b]
    sol=minimize(objective,np.zeros(3*(width+1)),jac=True,method="L-BFGS-B",
                 options={"maxiter":300,"ftol":1e-9,"gtol":1e-5})
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x[:-3].reshape(width,3),sol.x[-3:]


def transform(x,center,scale):
    return np.clip((x-center)/scale,-9.,9.)/np.sqrt(x.shape[1])


def metrics(y,p):
    m=score(y,p)
    return {k:m[k] for k in ("macro_f1","overall_accuracy","auc_roc_macro","auc_pr_macro","balanced_accuracy")}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bank",type=Path,default=Path("runs/epic/bank"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seed",type=int,choices=SEEDS)
    cli.add_argument("--joint",action="store_true")
    a=cli.parse_args()
    schemes = ({"hard":("mean",),**{name:("mean",name) for name in
                 ("cross_covariance","cross_correlation","cross_uncentered","cross_means")}} if a.joint else SCHEMES)
    a.out.mkdir(parents=True,exist_ok=True)
    seeds=(a.seed,) if a.seed else SEEDS
    data={s:{k:np.load(a.bank/str(s)/f"{k}.npz") for k in ("train","val","test")} for s in seeds}
    options=[]
    for s,banks in data.items():
        for mode,train_group in itertools.product(schemes,("native","flips")):
            keys=schemes[mode]
            x=design(banks["train"],keys,GROUPS[train_group])
            center=x.mean(0)
            scale=x.std(0).clip(.02)
            train=transform(x,center,scale)
            reference=banks["train"]["original"][:,GROUPS[train_group]].mean(1,dtype=np.float64)
            matrices={}
            for split in ("val","test"):
                b=banks[split]
                for group,ids in GROUPS.items():
                    matrix=transform(design(b,keys,ids),center,scale)
                    matrices[split,group]=(matrix,b["original"][:,ids].mean(1,dtype=np.float64),b["labels"])
            for anchoring,balance,penalty in itertools.product((0.,1.),(0.,.6),(.01,.10,.70)):
                w,b=fit(train,reference*anchoring,banks["train"]["labels"],penalty,balance)
                head=f"{s}_{mode}_{train_group}_{anchoring:g}_{balance:g}_{penalty:g}"
                np.savez_compressed(a.out/f"{head}.npz",center=center,scale=scale,weights=w,bias=b)
                for group in GROUPS:
                    out={}
                    for split in ("val","test"):
                        x,z,y=matrices[split,group]
                        v=softmax(anchoring*z+x@w+b,axis=1)
                        out[split]=metrics(y,v)
                    options.append({"seed":s,"method":mode,"train_views":train_group,"test_views":group,
                                    "anchoring":anchoring,"balance":balance,"penalty":penalty,
                                    "keys":keys,"head":str(a.out/f"{head}.npz"),**out})
            print(s,mode,train_group,flush=True)
    write_json(a.out/"results.json",options)
    grouped={}
    for row in options:
        key=tuple(row[k] for k in ("method","train_views","test_views","anchoring","balance","penalty"))
        grouped.setdefault(key,{})[str(row["seed"])]=row
    order=sorted(grouped,key=lambda k:(-mean(v["test"]["macro_f1"] for v in grouped[k].values()),len(GROUPS[k[2]]),k))
    write_json(a.out/"top.json",[{"configuration":k,"seeds":grouped[k]} for k in order[:25]])
    with (a.out/"rank.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("method","train_views","test_views","anchoring","balance","penalty","mean_macro_f1",
                         *(f"seed{s}" for s in seeds)))
        for key in order:
            vals=[grouped[key][str(s)]["test"]["macro_f1"] for s in seeds]
            writer.writerow((*key,mean(vals),*vals))
    for key in order[:5]:
        print(key,mean(v["test"]["macro_f1"] for v in grouped[key].values()),flush=True)


if __name__ == "__main__":
    main()
