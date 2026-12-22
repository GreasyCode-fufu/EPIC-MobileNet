"""Fit task-conditional consistency for the EPIC convex evidence head."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

from audit.epic_convex import GROUPS,SCHEMES,design,metrics,transform
from audit.epic_protocol import SEEDS,write_json


def axes(z):
    return np.stack((z[...,2]-logsumexp(z[...,:2],axis=-1),z[...,1]-z[...,0]),axis=-1)


def posterior(x,z,w,b,anchor):
    n,m=expit(x@w+b+anchor*axes(z).mean(1)).T
    return np.column_stack(((1.-n)*(1.-m),(1.-n)*m,n))


def covariances(x,z):
    d=x-x.mean(1,keepdims=True)
    d=d.reshape(-1,x.shape[-1])
    g=z-z.mean(1,keepdims=True)
    return d.T@d/len(d), d.T@g.flatten()/len(d)


def fit(X,Z,y,cov,refcov,reg,consistency,anchor,balance):
    d=X.shape[1]
    mass=np.bincount(y)[y].astype(float)**-balance
    mass/=mass.sum()
    def objective(p):
        w,b=p[:-1],p[-1]
        logit=X@w+b+anchor*Z
        drift=cov@w
        loss=np.sum(mass*(np.logaddexp(0,logit)-y*logit))+.5*reg*np.dot(w,w)+.025*b*b
        loss+=consistency*(.5*np.dot(w,drift)+anchor*np.dot(w,refcov))
        err=(expit(logit)-y)*mass
        derivative=X.T@err+reg*w+consistency*(drift+anchor*refcov)
        return loss,np.r_[derivative,err.sum()+.05*b]
    r=minimize(objective,np.zeros(d+1),jac=True,method="L-BFGS-B",options={"gtol":1e-5,"maxiter":250})
    if not r.success:
        raise RuntimeError(r.message)
    return r.x[:-1],r.x[-1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    for split in ("train","val","test"):
        with np.load(Path("runs/epic/orbit_bank")/str(a.seed)/f"{split}.npz") as f:
            data[split]={k:f[k] for k in ("mean","radial","roughness","original","labels")}
    train=data["train"]
    original_rates=axes(train["original"].astype(np.float64))
    results=[]
    for name in ("hard","mean_radial","mean_roughness"):
        keys=SCHEMES[name]
        raw=np.concatenate([train[k] for k in keys],2).astype(np.float64)
        center=raw.mean((0,1))
        scale=raw.std((0,1)).clip(.02)
        x=transform(raw.reshape(-1,raw.shape[-1]),center,scale).reshape(raw.shape)
        banks={}
        for j in range(2):
            choose=train["labels"]<2 if j==1 else np.ones(len(x),dtype=bool)
            labels=(train["labels"][choose]==(1 if j==1 else 2)).astype(np.int64)
            xi=x[choose]
            zj=original_rates[choose,:,j]
            cov,refcov=covariances(xi,zj)
            banks[j]=(xi.reshape(-1,xi.shape[-1]),zj.flatten(),np.repeat(labels,xi.shape[1]),cov,refcov)
        ready={}
        for split in ("val","test"):
            for group,ids in GROUPS.items():
                b=data[split]
                f=transform(design(b,keys,ids),center,scale)
                ready[split,group]=(f,b["original"][:,ids].astype(np.float64),b["labels"])
        for reg,cons,anchor,balance in itertools.product((.008,.045),(.0,1.5,5.,12.),(0.,1.),(0.,.5)):
            for multiplier in (1.,2.5):
                f=[fit(*banks[j],reg,cons*(1. if j==0 else multiplier),anchor,balance) for j in range(2)]
                w,b=map(np.stack,zip(*f,strict=True))
                w=w.T
                head=a.out/f"{a.seed}_{name}_{reg:g}_{cons:g}_{anchor:g}_{balance:g}_{multiplier:g}.npz"
                np.savez_compressed(head,center=center,scale=scale,weights=w,bias=b)
                for group in GROUPS:
                    row={"seed":a.seed,"method":name,"train_views":f"d4_axis_{cons:g}_{multiplier:g}",
                         "test_views":group,"anchoring":anchor,"balance":balance,"penalty":reg,
                         "keys":keys,"head":str(head),"head_kind":"axes","consistency":cons,
                         "lesion_multiplier":multiplier}
                    for split in ("val","test"):
                        features,logits,labels=ready[split,group]
                        row[split]=metrics(labels,posterior(features,logits,w,b,anchor))
                    results.append(row)
        print(a.seed,name,flush=True)
    write_json(a.out/f"seed{a.seed}.json",results)


if __name__=="__main__":
    main()
