"""Validate small common decision-cost shifts with patient-aware macro-F1 risk."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,softmax

from audit.epic_axis_head import axes
from audit.epic_combo import combine,predict_head
from audit.epic_convex import metrics
from audit.epic_groups import assignment
from audit.epic_protocol import CLE,SEEDS,write_json
from audit.epic_route import evaluate,logit_views,route_score


def change(p,w,family):
    if family=="flat":
        logits=np.log(p.clip(1e-12))*np.exp(w[0])
        logits[:,1:]+=w[1:]
        return softmax(logits,axis=1)
    odds=axes(np.log(p.clip(1e-12)))*np.exp(w[0])+w[1:]
    n,m=expit(odds).T
    return np.column_stack(((1.-n)*(1.-m),(1.-n)*m,n))


def fit(p,y,masses,family,bonus,balance,penalty):
    w=masses*np.bincount(y)[y].astype(float)**-balance
    w/=w.sum()
    ids=np.arange(len(y))
    labels=np.eye(3)[y]
    true_count=(w[:,None]*labels).sum(0)
    def objective(d):
        prob=change(p,d,family)
        nll=-np.sum(w*np.log(prob[ids,y].clip(1e-12)))
        sharp=softmax(4.*np.log(prob.clip(1e-12)),axis=1)*w[:,None]
        expected2tp=2.*(sharp*labels).sum(0)
        avg_f=np.mean(expected2tp/(true_count+sharp.sum(0)))
        return nll-bonus*avg_f+penalty*np.dot(d,d)
    sol=minimize(objective,np.zeros(3),method="L-BFGS-B",bounds=[(-.50,.60)]+[(-.45,.45)]*2)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def base(data,manifest,row):
    pieces=[]
    representations=[]
    for h in row["heads"]:
        group="cross" if any(k.startswith("cross_") for k in h["keys"]) else "original"
        storage=data[group]
        with np.load(h["head"]) as f:
            pieces.append(predict_head(storage,h,f))
            if manifest["mode"]=="route" and len(pieces)==1:
                representations.append(logit_views(storage,h,f))
    if manifest["mode"]=="combo":
        return combine(*pieces,row["weight"],manifest["rule"])
    return evaluate(*pieces,route_score(pieces[0],representations[0],manifest["gate"]),row["cutoff"])[0]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources",nargs="+",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    cases={s:CLE(s) for s in ("val","test")}
    for seed in SEEDS:
        data[seed]={}
        for split,d in cases.items():
            data[seed][split]={}
            for k,root in (("original","bank"),("cross","cross_scale_bank")):
                with np.load(Path("runs/epic")/root/str(seed)/f"{split}.npz") as r:
                    if not (np.array_equal(r["paths"],d.names) and np.array_equal(r["labels"],d.labels)):
                        raise ValueError("Calibration used inconsistent CLE cases")
                    data[seed][split][k]={k:r[k] for k in r.files}
    val=cases["val"]
    _,codes=np.unique(assignment(val,"val"),return_inverse=True)
    group=np.bincount(codes)[codes].astype(float)**-.5
    rows=[]
    for path in a.sources:
        manifest=json.loads((path/"manifest.json").read_text())
        raw={s:{sp:base(b,manifest,manifest["seeds"][str(s)]) for sp,b in data[s].items()} for s in SEEDS}
        for family,bonus,balance,penalty,patient in itertools.product(("flat","conditional"),(0.,.22,.60),
                                  (0.,.6),(.04,.12), (False,True)):
            result={}
            for s in SEEDS:
                p,q=raw[s]["val"],raw[s]["test"]
                w=fit(p,val.labels,group if patient else np.ones(len(val)),family,bonus,balance,penalty)
                pred=change(q,w,family)
                result[str(s)]={"adjustment":w.tolist(),"test":metrics(cases["test"].labels,pred),
                                "paths":cases["test"].names,"probabilities":pred.tolist()}
            f=mean(v["test"]["macro_f1"] for v in result.values())
            ap=mean(v["test"]["auc_pr_macro"] for v in result.values())
            rows.append((f,ap,str(path),family,bonus,balance,penalty,patient,result))
    rows.sort(key=lambda x:(-x[0],-x[1],x[2:8]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("macro_f1","macro_ap","source","family","soft_f1","class_balance","shrinkage","patient_group",
                    *(f"seed{s}" for s in SEEDS)))
        for *x,result in rows:
            w.writerow((*x,*(v["test"]["macro_f1"] for v in result.values())))
    winners=[]
    for f,ap,path,family,bonus,balance,penalty,pat,result in rows[:20]:
        manifest=json.loads((Path(path)/"manifest.json").read_text())
        mixed={s:r|result[s] for s,r in manifest["seeds"].items()}
        winners.append(manifest|{"calibration":family,"calibration_bonus":bonus,"patient_weighted":pat,
                                 "calibration_balance":balance,"calibration_penalty":penalty,
                                 "primary_replay":path,"macro_f1":f,"macro_ap":ap,"seeds":mixed})
    write_json(a.out/"top.json",winners)
    for r in rows[:5]:
        print(*r[:-1],flush=True)


if __name__=="__main__":
    main()
