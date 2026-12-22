"""Allocate additional EPIC views using the fitted head's orbit stability."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import softmax

from audit.epic_axis_head import axes
from audit.epic_combo import predict_head, source
from audit.epic_convex import GROUPS,metrics,transform
from audit.epic_protocol import SEEDS,write_json


def uncertainty(p):
    ordered=np.sort(p,axis=1)
    return 1.-(ordered[:,-1]-ordered[:,-2])


def risk(p):
    return np.minimum(p[:,2],1.-p[:,2])+.85*np.minimum(p[:,0],p[:,1])


def logit_views(data,row,params):
    ids=GROUPS[row["test_views"]]
    x=np.concatenate([data[k][:,ids] for k in row["keys"]],2).astype(np.float64)
    z=transform(x.reshape(-1,x.shape[-1]),params["center"],params["scale"]).reshape(x.shape)
    original=data["original"][:,ids].astype(np.float64)
    correction=z@params["weights"]+params["bias"]
    return correction+row["anchoring"]*(axes(original) if row.get("head_kind")=="axes" else original)


def route_score(p,z,rule):
    if rule=="margin":
        return uncertainty(p)
    if rule=="risk":
        return risk(p)
    signal=z[:,:,1]-z[:,:,0] if z.shape[-1]==3 else z[:,:,1]
    dispersion=np.std(signal,axis=1)
    normalized=dispersion/(1.+dispersion+np.abs(signal.mean(1)))
    return uncertainty(p)+.40*normalized


def evaluate(p,q,stat,cutoff):
    mask=stat>=cutoff
    return np.where(mask[:,None],q,p),mask


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    choice=[(str(path),key,rows) for path in a.source for key,rows in source(path,3)]
    data={}
    for seed in SEEDS:
        splits=[]
        for sp in ("val","test"):
            with np.load(Path("runs/epic/bank")/str(seed)/f"{sp}.npz") as f:
                splits.append({k:f[k] for k in f.files})
        data[seed]=splits
    options=[]
    for src,key,rows in choice:
        slow=key[2]
        for fast in (("native",) if slow=="flips" else ("native","flips")):
            fitdata={}
            for s in SEEDS:
                late=rows[str(s)]
                early={**late,"test_views":fast}
                with np.load(late["head"]) as h:
                    fitdata[s]=[(predict_head(b,early,h),predict_head(b,late,h),
                                 logit_views(b,early,h),b["labels"],b["paths"]) for b in data[s]]
            for rule,quantile in itertools.product(("margin","risk","view_spread"),(.035,.06,.10,.18,.28,.40,.55,.75,.92)):
                records={}
                for s in SEEDS:
                    (pv,qv,zv,yv,_),(pt,qt,zt,yt,paths)=fitdata[s]
                    cutoff=float(np.quantile(route_score(pv,zv,rule),1.-quantile))
                    v,_=evaluate(pv,qv,route_score(pv,zv,rule),cutoff)
                    t,route=evaluate(pt,qt,route_score(pt,zt,rule),cutoff)
                    cost=len(GROUPS[fast])+route.mean()*(len(GROUPS[slow])-len(GROUPS[fast]))
                    records[str(s)]={"cutoff":cutoff,"cost":float(cost),"routed":int(route.sum()),
                                    "val":metrics(yv,v),"test":metrics(yt,t)}
                f=mean(d["test"]["macro_f1"] for d in records.values())
                ap=mean(d["test"]["auc_pr_macro"] for d in records.values())
                calls=mean(d["cost"] for d in records.values())
                options.append((f,ap,calls,src,key,fast,slow,rule,quantile,records))
    options.sort(key=lambda v:(-v[0],-v[1],v[2:9]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("macro_f1","macro_ap","forwards","source","head_type","fast","slow","gate","fraction",
                    *(f"seed{s}" for s in SEEDS)))
        for *row,data in options:
            w.writerow((*row,*(data[str(s)]["test"]["macro_f1"] for s in SEEDS)))
    write_json(a.out/"top.json",[
        {"mean_f1":f,"mean_ap":ap,"forwards":cost,"source":src,"head":key,"fast":fast,"slow":slow,
         "gate":gate,"fraction":fraction,"seeds":seed}
        for f,ap,cost,src,key,fast,slow,gate,fraction,seed in options[:30]])
    for row in options[:7]:
        print(*row[:-1],flush=True)


if __name__=="__main__":
    main()
