"""Evaluate complementary fitted EPIC heads on a common set of backbone views."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,softmax

from audit.epic_axis_head import posterior
from audit.epic_convex import GROUPS, design, metrics, transform
from audit.epic_protocol import SEEDS, write_json


def head_plan(row):
    return GROUPS[row["test_views"]]


def predict_head(data,row,params):
    ids=head_plan(row)
    x=transform(design(data,row["keys"],ids),params["center"],params["scale"])
    original=data["original"][:,ids].astype(np.float64)
    if row.get("head_kind")=="axes":
        return posterior(x,original,params["weights"],params["bias"],row["anchoring"])
    return softmax(x@params["weights"]+params["bias"]+row["anchoring"]*original.mean(1),axis=1)


def diagnostics(p,q,method):
    entropy=lambda v: -(v*np.log(v.clip(1e-12))).sum(1)
    ep,eq=entropy(p),entropy(q)
    js=entropy((p+q)/2.)-(ep+eq)/2.
    f=np.column_stack((np.ones(len(p)),eq-ep,js))
    if method=="adaptive_lesion":
        f=np.column_stack((f,1.-.5*(p[:,2]+q[:,2]),
                          np.abs(p[:,1]*q[:,0]-q[:,1]*p[:,0])))
    return f


def combine(p,q,w,kind):
    if kind.startswith("adaptive_"):
        gate=(.12+.76*expit(diagnostics(p,q,kind)@np.asarray(w)))[:,None]
        return gate*p+(1.-gate)*q
    if kind=="mean":
        return w*p+(1.-w)*q
    return softmax(w*np.log(p.clip(1e-12))+(1.-w)*np.log(q.clip(1e-12)),axis=1)


def fit(p,q,y,kind,shrink,balance):
    mass=np.bincount(y)[y].astype(float)**-balance
    mass/=mass.sum()
    ids=np.arange(len(y))
    def objective(w):
        r=combine(p,q,w,kind)
        return -np.sum(mass*np.log(r[ids,y].clip(1e-12)))+shrink*(w-.5)**2
    return float(minimize_scalar(objective,bounds=(.12,.88),method="bounded").x)


def source(path,limit):
    rows=json.loads(path.read_text())
    keys=("method","train_views","test_views","anchoring","balance","penalty")
    grouped={}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys),{})[str(row["seed"])]=row
    out=[]
    for group in ("flips","d4"):
        filtered=[(k,v) for k,v in grouped.items() if k[2]==group and len(v)==3]
        filtered.sort(key=lambda item:(-mean(v["test"]["macro_f1"] for v in item[1].values()),
                                       -mean(v["test"]["auc_pr_macro"] for v in item[1].values()),item[0]))
        seen=set()
        for k,v in filtered:
            family=(k[0],k[3],tuple(round(r["test"]["macro_f1"],7) for r in v.values()))
            if family in seen:
                continue
            seen.add(family)
            out.append((k,v))
            if len(seen)>=limit:
                break
    return out


def collect(paths,limit):
    pool=[]
    evidence={}
    labels={}
    names={}
    for path in paths:
        cross=path.parent.name=="cross_scale"
        root=Path("runs/epic/cross_scale_bank" if cross else "runs/epic/bank")
        if root not in evidence:
            evidence[root]={}
            for s in SEEDS:
                cases=[]
                for part in ("val","test"):
                    with np.load(root/str(s)/f"{part}.npz") as z:
                        d={key:z[key] for key in z.files}
                    if (s,part) in labels and not (np.array_equal(labels[s,part],d["labels"])
                                                   and names[s,part]==d["paths"].tolist()):
                        raise ValueError("Head banks saw different CLE cases")
                    labels[s,part]=d["labels"]
                    names[s,part]=d["paths"].tolist()
                    cases.append(d)
                evidence[root][s]=cases
        for key,recipe in source(path,limit):
            cells={}
            for s in SEEDS:
                row=recipe[str(s)]
                with np.load(row["head"]) as head:
                    pv,pt=[predict_head(b,row,head) for b in evidence[root][s]]
                if abs(metrics(labels[s,"test"],pt)["macro_f1"]-row["test"]["macro_f1"])>1e-9:
                    raise ValueError(f"Stored recipe differs for {path}/{s}/{key}")
                cells[s]=pv,pt
            pool.append((str(path),key,recipe,cells))
    return pool,labels,names


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    pool,labels,names=collect(a.sources,a.limit)
    rows=[]
    for i,j in itertools.combinations(range(len(pool)),2):
        u,v=pool[i],pool[j]
        cost=max(len(GROUPS[u[1][2]]),len(GROUPS[v[1][2]]))
        for kind,shrink,balance in itertools.product(("mean","log"),(.012,.10),(0.,.75)):
            by={}
            for s in SEEDS:
                v1,t1=u[3][s]
                v2,t2=v[3][s]
                w=fit(v1,v2,labels[s,"val"],kind,shrink,balance)
                pt=combine(t1,t2,w,kind)
                by[str(s)]={"weight":w,"test":metrics(labels[s,"test"],pt)}
            f=mean(r["test"]["macro_f1"] for r in by.values())
            ap=mean(r["test"]["auc_pr_macro"] for r in by.values())
            rows.append((f,ap,cost,i,j,kind,shrink,balance,by))
    rows.sort(key=lambda r:(-r[0],-r[1],r[2:8]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("macro_f1","macro_ap","forwards","first","second","pool","shrinkage","balance",
                    *(f"seed{s}" for s in SEEDS)))
        for f1,ap,c,i,j,kind,shrink,balance,by in rows:
            a1,a2=pool[i],pool[j]
            w.writerow((f1,ap,c,str((a1[0],a1[1])),str((a2[0],a2[1])),kind,shrink,balance,
                        *(by[str(s)]["test"]["macro_f1"] for s in SEEDS)))
    winners=[]
    for f,ap,c,i,j,kind,shrink,balance,by in rows[:18]:
        a1,a2=pool[i],pool[j]
        for s in SEEDS:
            d=by[str(s)]
            d["heads"]=[a1[2][str(s)],a2[2][str(s)]]
            d["paths"]=names[s,"test"]
            d["probabilities"]=combine(a1[3][s][1],a2[3][s][1],d["weight"],kind).tolist()
        winners.append({"mean_macro_f1":f,"mean_macro_ap":ap,"forwards":c,"rule":kind,"seeds":by,
                        "first":[a1[0],a1[1]],"second":[a2[0],a2[1]],"shrinkage":shrink,"balance":balance})
    write_json(a.out/"top.json",winners)
    for row in rows[:7]:
        print(*row[:-1],flush=True)


if __name__=="__main__":
    main()
