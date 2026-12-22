"""Fit EPIC decision boundaries with a quadratic within-image consistency term."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

from audit.epic_convex import GROUPS, SCHEMES, design, metrics, transform
from audit.epic_protocol import SEEDS, write_json


def fit(x,ref,y,regularization,consistency,anchor,auxiliary=None,case_weights=None):
    n,g,d=x.shape
    dx=x-x.mean(1,keepdims=True)
    dz=anchor*(ref-ref.mean(1,keepdims=True))
    case=np.ones(n) if case_weights is None else np.asarray(case_weights,dtype=np.float64)
    weights=np.repeat(case/(case.sum()*g),g)
    flat=dx.reshape(-1,d)
    # Fixed design makes this a convex positive semidefinite quadratic.
    cov=(flat.T*weights)@flat
    cross=(flat.T*weights)@dz.reshape(-1,3)
    if auxiliary is not None:
        cov=cov+auxiliary
    labels=np.repeat(y,g)
    indicators=np.eye(3)[labels]
    x=x.reshape(-1,d)
    z=ref.reshape(-1,3)*anchor
    idx=np.arange(len(labels))
    def objective(p):
        weight=p[:-3].reshape(d,3)
        bias=p[-3:]
        logits=z+x@weight+bias
        lp=logits-logsumexp(logits,axis=1,keepdims=True)
        err=(np.exp(lp)-indicators)*weights[:,None]
        cw=cov@weight
        loss=-np.sum(lp[idx,labels]*weights)
        loss+=.5*regularization*np.sum(weight*weight)+.02*np.sum(bias*bias)
        loss+=consistency*(.5*np.sum(weight*cw)+np.sum(weight*cross))
        grad=x.T@err+regularization*weight+consistency*(cw+cross)
        return loss,np.r_[grad.ravel(),err.sum(0)+.04*bias]
    result=minimize(objective,np.zeros(d*3+3),jac=True,method="L-BFGS-B",
                    options={"maxiter":400,"gtol":1e-5})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:-3].reshape(d,3),result.x[-3:]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--bank",type=Path,default=Path("runs/epic/bank"))
    p.add_argument("--expanded",action="store_true")
    p.add_argument("--mask-controls",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    for split in ("train","val","test"):
        with np.load(a.bank/str(a.seed)/f"{split}.npz") as bank:
            data[split]={k:bank[k] for k in bank.files}
    results=[]
    modes=("hard","mean_radial","mean_roughness") if a.expanded else ("hard","mean_radial","mean_roughness","soft_texture")
    schemes=SCHEMES
    if a.mask_controls:
        modes=("hard","closed","ellipse","complete","combined_completion")
        schemes={"hard":("mean",),"closed":("closed",),"ellipse":("ellipse",),"complete":("complete",),
                 "combined_completion":("mean","ellipse","complete")}
    if a.expanded or a.mask_controls:
        configurations=((.003,.009,.018,.040),(0.,1.6,3.2,6.4,12.8),(0.,))
    else:
        configurations=((.012,.10),(.0,.15,.7,2.5),(0.,1.))
    for mode in modes:
        keys=schemes[mode]
        x=np.concatenate([data["train"][k] for k in keys],2).astype(np.float64)
        center=x.mean((0,1))
        scale=x.std((0,1)).clip(.02)
        x=transform(x.reshape(-1,x.shape[-1]),center,scale).reshape(x.shape)
        test={}
        for split in ("val","test"):
            for group,ids in GROUPS.items():
                one=data[split]
                test[split,group]=(transform(design(one,keys,ids),center,scale),
                                   one["original"][:,ids].mean(1,dtype=np.float64),one["labels"])
        for reg,cons,anchor in itertools.product(*configurations):
            w,b=fit(x,data["train"]["original"],data["train"]["labels"],reg,cons,anchor)
            head=a.out/f"{a.seed}_{mode}_{reg:g}_{cons:g}_{anchor:g}.npz"
            np.savez_compressed(head,center=center,scale=scale,weights=w,bias=b)
            for group in GROUPS:
                row={"seed":a.seed,"method":mode,"train_views":"orbit_mask" if a.mask_controls else "orbit_invariance" if a.expanded else "flip_invariance",
                     "test_views":group,"anchoring":anchor,"balance":cons,"penalty":reg,
                     "keys":keys,"head":str(head),"consistency":cons}
                for split in ("val","test"):
                    matrix,z,y=test[split,group]
                    row[split]=metrics(y,softmax(matrix@w+b+anchor*z,axis=1))
                results.append(row)
        print(a.seed,mode,flush=True)
    write_json(a.out/f"seed{a.seed}.json",results)


if __name__=="__main__":
    main()
