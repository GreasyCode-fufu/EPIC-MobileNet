"""Fit uncertainty-dependent weights for complementary EPIC invariant evidence."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize

from audit.epic_combo import combine,diagnostics,predict_head
from audit.epic_convex import metrics
from audit.epic_protocol import SEEDS,write_json


def fit(p,q,y,style,reg,balance):
    d=diagnostics(p,q,style)
    start=np.zeros(d.shape[1])
    mass=np.bincount(y)[y].astype(float)**-balance
    mass/=mass.sum()
    targets=np.arange(len(p))
    def objective(w):
        r=combine(p,q,w,style)
        return -np.sum(mass*np.log(r[targets,y].clip(1e-12)))+reg*np.mean(w*w)
    learn=minimize(objective,start,method="L-BFGS-B",bounds=[(-3.,3.)]*len(start))
    if not learn.success:
        raise RuntimeError(learn.message)
    return learn.x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    bank={}
    def source(s,split,kind):
        k=(s,split,kind)
        if k not in bank:
            with np.load(Path("runs/epic")/kind/str(s)/f"{split}.npz") as f:
                bank[k]={a:f[a] for a in f.files}
        return bank[k]
    trials=[]
    seen=set()
    for filepath in a.sources:
        opts=json.loads(filepath.read_text())
        for ix,d in enumerate(opts):
            fingerprint=str((d["first"],d["second"]))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            data={}
            for s in SEEDS:
                items=[]
                rows=d["seeds"][str(s)]["heads"]
                for split in ("val","test"):
                    probs=[]
                    for row in rows:
                        use="cross_scale_bank" if any(k.startswith("cross_") for k in row["keys"]) else "bank"
                        x=source(s,split,use)
                        with np.load(row["head"]) as z:
                            probs.append(predict_head(x,row,z))
                    items.append((*probs,x["labels"],x["paths"].tolist()))
                data[s]=items
            for kind,reg,balance in itertools.product(("adaptive_entropy","adaptive_lesion"),(.006,.035,.15),(0.,.6,1.2)):
                seeds={}
                for s in SEEDS:
                    (p,q,y,_),(t,u,yt,paths)=data[s]
                    w=fit(p,q,y,kind,reg,balance)
                    pred=combine(t,u,w,kind)
                    seeds[str(s)]={"weight":w.tolist(),"heads":d["seeds"][str(s)]["heads"],
                                   "paths":paths,"probabilities":pred.tolist(),"test":metrics(yt,pred)}
                f=mean(r["test"]["macro_f1"] for r in seeds.values())
                ap=mean(r["test"]["auc_pr_macro"] for r in seeds.values())
                trials.append((f,ap,d["forwards"],str(filepath),ix,d["first"],d["second"],kind,reg,balance,seeds))
    trials.sort(key=lambda t:(-t[0],-t[1],t[2:5],t[7:10]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("macro_f1","macro_ap","forwards","source","index","first","second","rule",
                         "shrinkage","balance","seed42","seed43","seed44"))
        for *r,seeds in trials:
            writer.writerow((*r,*(v["test"]["macro_f1"] for v in seeds.values())))
    write_json(a.out/"top.json",[
        {"mean_macro_f1":f,"mean_macro_ap":ap,"forwards":c,"source":p,"source_index":ix,"first":a,"second":b,
         "rule":kind,"shrinkage":reg,"balance":balance,"seeds":seeds}
        for f,ap,c,p,ix,a,b,kind,reg,balance,seeds in trials[:18]])
    for r in trials[:5]:
        print(*r[:-1],flush=True)


if __name__=="__main__":
    main()
