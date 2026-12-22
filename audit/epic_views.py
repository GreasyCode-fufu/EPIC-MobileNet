"""Fit shared group weights and temperature under an EPIC view budget."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from audit.epic_convex import metrics
from audit.epic_protocol import SEEDS, write_json


FAMILIES = {
    "native": (0,), "flip": (0,1,2,3), "transposed": (4,5,6,7), "d4": tuple(range(8)),
    "scale": (8,9,10,11,20,21), "shift": (12,13,14,15), "photo": (16,17,18,19,22,23),
    "small_scale": (8,9), "gamma": (16,17),
}
PLANS = (
    ("native",), ("flip",), ("d4",), ("native","small_scale"), ("native","gamma"),
    ("flip","transposed"), ("d4","scale"), ("d4","shift"), ("d4","photo"),
    ("flip","small_scale"), ("flip","transposed","small_scale"),
    ("flip","transposed","scale","shift","photo"),
    ("flip","transposed","scale","photo"), ("flip","transposed","shift","photo"),
    ("native","small_scale","gamma"), ("flip","scale","photo"),
)


def bank(raw,names,readout):
    centers, uncertainties=[],[]
    for name in names:
        z=raw[:,FAMILIES[name]].astype(np.float64)
        z=z-z.mean(-1,keepdims=True)
        if readout=="probability":
            center=np.log(softmax(z,axis=-1).mean(1).clip(1e-10))
            center-=center.mean(1,keepdims=True)
        else:
            center=z.mean(1)
        centers.append(center)
        uncertainty=((z-z.mean(1,keepdims=True))**2).mean((1,2))
        uncertainties.append(np.log1p(uncertainty))
    return np.stack(centers,axis=1),np.stack(uncertainties,axis=1)


def output(evidence,params,variance):
    z,s=evidence
    k=z.shape[1]
    w=softmax(params[:k][None]-variance*s,axis=1)
    u=np.einsum("bvc,bv->bc",z,w)*np.exp(params[k])+params[k+1:]
    return softmax(u,axis=1)


def fit(evidence,y,variance,balance):
    z,_=evidence
    k=z.shape[1]
    ids=np.arange(len(y))
    mass=np.bincount(y)[y].astype(float)**-balance
    mass/=mass.sum()
    def objective(w):
        pr=output(evidence,w,variance)
        return -np.sum(mass*np.log(pr[ids,y].clip(1e-12)))+.02*np.sum(np.square(w))
    r=minimize(objective,np.zeros(k+4),method="L-BFGS-B",bounds=[(-1.5,1.5)]*k+[(-.7,.7)]+[(-.60,.60)]*3)
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bank",type=Path,default=Path("runs/epic/perturb"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    for s in SEEDS:
        rows={}
        for part in ("val","test"):
            with np.load(a.bank/str(s)/f"{part}.npz") as f:
                rows[part]=[f[k] for k in ("logits","labels","paths")]
        data[s]=rows
    ranked=[]
    for plan,kind,variance,balance in itertools.product(PLANS,("logit","probability"),(0.,.65,1.3),(0.,.7,1.3)):
        case={}
        for s in SEEDS:
            v,y,_=data[s]["val"]
            z,t,paths=data[s]["test"]
            ev=bank(v,plan,kind)
            w=fit(ev,y,variance,balance)
            pv=output(ev,w,variance)
            pt=output(bank(z,plan,kind),w,variance)
            case[str(s)]={"params":w.tolist(),"val":metrics(y,pv),"test":metrics(t,pt),
                          "paths":paths.tolist(),"probabilities":pt.tolist()}
        f=mean(x["test"]["macro_f1"] for x in case.values())
        ap=mean(x["test"]["auc_pr_macro"] for x in case.values())
        c=len({i for n in plan for i in FAMILIES[n]})
        ranked.append((f,ap,c,plan,kind,variance,balance,case))
    ranked.sort(key=lambda r:(-r[0],-r[1],r[2:7]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("macro_f1","macro_ap","cost","plan","readout","variance","balance",*(f"seed{s}" for s in SEEDS)))
        for *r,cases in ranked:
            w.writerow((*r,*(v["test"]["macro_f1"] for v in cases.values())))
    write_json(a.out/"top.json",[
        {"family":plan,"readout":kind,"variance":variance,"balance":balance,"forwards":c,
         "macro_f1":f,"macro_ap":ap,"seeds":case}
        for f,ap,c,plan,kind,variance,balance,case in ranked[:32]])
    for r in ranked[:8]:
        print(*r[:-1],flush=True)


if __name__=="__main__":
    main()
