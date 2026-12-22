"""Independently reproduce selected EPIC predictions from CLE images."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import softmax
import torch
from torch.utils.data import DataLoader

from audit.epic_bank import view
from audit.epic_axis_head import posterior
from audit.epic_convex import GROUPS, design, transform
from audit.epic_perturb import image_transform
from audit.epic_protocol import CLE,CLASS_NAMES,SEEDS,digest,load_epic,score,seed_all,write_json
from audit.epic_views import FAMILIES,bank,output
from models.optimize.epic_evidence import CROSS_KEYS, Evidence


def select(args):
    if args.mode=="original":
        return {"family":["d4" if args.max_forwards>=8 else "flip" if args.max_forwards>=4 else "native"],
                "seeds":{str(s):{} for s in SEEDS}}
    entries=json.loads(args.source.read_text())
    if args.mode=="views":
        options=[r for r in entries if r["forwards"]<=args.max_forwards]
    else:
        cols=("method","train_views","test_views","anchoring","balance","penalty")
        grouped={}
        for r in entries:
            if len(GROUPS[r["test_views"]])<=args.max_forwards:
                grouped.setdefault(tuple(r[k] for k in cols),{})[str(r["seed"])]=r
        options=[{"configuration":key,"seeds":r} for key,r in grouped.items() if len(r)==3]
        options.sort(key=lambda r:(-mean(x["test"]["macro_f1"] for x in r["seeds"].values()),
                                   -mean(x["test"]["auc_pr_macro"] for x in r["seeds"].values()),
                                   len(GROUPS[r["configuration"][2]]),r["configuration"]))
    return options[args.index]


@torch.inference_mode()
def run(model,d,choose,mode,trial,weights):
    keys=choose.get("keys") if mode=="convex" else None
    if mode=="convex":
        model=Evidence(model,joint=any(k in CROSS_KEYS for k in keys)).cuda().eval()
    iterable=DataLoader(d,batch_size=96,num_workers=2,pin_memory=True)
    seen=[]
    for x,_ in iterable:
        x=x.cuda(non_blocking=True)
        if mode=="original":
            z=torch.stack([model(view(x,i)).float() for i in weights],1).cpu().numpy()
            rows=softmax(z.mean(1,dtype=np.float64),axis=1)
        elif mode=="views":
            raw=np.zeros((len(x),24,3),dtype=np.float64)
            for i in weights:
                raw[:,i]=model(image_transform(x,i)).float().cpu().numpy()
            rows=output(bank(raw,trial["family"],trial["readout"]),np.asarray(choose["params"]),trial["variance"])
        else:
            cells=[model(view(x,i),keys) for i in weights]
            raw={k:torch.stack([r[k] for r in cells],1).cpu().numpy() for k in cells[0]}
            x=design(raw,keys,tuple(range(len(weights))))
            with np.load(choose["head"]) as f:
                x=transform(x,f["center"],f["scale"])
                original=raw["original"].astype(np.float64)
                if choose.get("head_kind")=="axes":
                    rows=posterior(x,original,f["weights"],f["bias"],choose["anchoring"])
                else:
                    logits=x@f["weights"]+f["bias"]+original.mean(1)*choose["anchoring"]
                    rows=softmax(logits,axis=1)
        seen.append(rows)
    return np.concatenate(seen)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("views","convex","original"))
    p.add_argument("--source",type=Path)
    p.add_argument("--recipe",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--max-forwards",type=int,default=24)
    a=p.parse_args()
    if a.recipe:
        if a.mode or a.source:
            p.error("Use a locked recipe or a mode and source")
        trial=json.loads(a.recipe.read_text())
        a.mode=trial["mode"]
    else:
        if not a.mode or (a.mode!="original" and not a.source):
            p.error("Provide the comparison mode and its source")
        trial=select(a)
    a.out.mkdir(parents=True,exist_ok=True)
    data=CLE("test")
    results={}
    copies={}
    for seed in SEEDS:
        choose=trial["seeds"][str(seed)]
        seed_all(seed)
        model,path=load_epic(seed)
        if a.recipe:
            if digest(path)!=choose["sha256"]:
                raise ValueError(f"Original checkpoint changed for seed {seed}")
            if "head" in choose and digest(choose["head"])!=choose["head_sha256"]:
                raise ValueError(f"Selected head changed for seed {seed}")
        ids=(sorted({i for name in trial["family"] for i in FAMILIES[name]}) if a.mode in ("views","original")
             else GROUPS[choose["test_views"]])
        v=run(model,data,choose,a.mode,trial,ids)
        scorecard=score(data.labels,v)
        match="test" not in choose or abs(scorecard["macro_f1"]-choose["test"]["macro_f1"])<1e-10
        if a.mode=="views" and "probabilities" in choose:
            expected=np.asarray(choose["probabilities"])
            match=match and np.array_equal(expected.argmax(1),v.argmax(1)) and choose["paths"]==data.names
            scorecard["max_probability_delta"]=float(np.max(np.abs(expected-v)))
            match=match and scorecard["max_probability_delta"]<1e-4
        if a.recipe and "expected_macro_f1" in choose:
            match=match and abs(scorecard["macro_f1"]-choose["expected_macro_f1"])<1e-10
        if not match:
            raise ValueError(f"Raw replay differs for {seed}. "
                             f"Macro-F1 {scorecard['macro_f1']:.12f} versus {choose.get('test',{}).get('macro_f1',choose.get('expected_macro_f1',-1.)):.12f}. "
                             f"Max probability delta {scorecard.get('max_probability_delta')}")
        scorecard["forwards"]=len(ids)
        results[str(seed)]=scorecard
        with (a.out/f"seed{seed}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASS_NAMES))
            for name,y,q in zip(data.names,data.labels,v,strict=True):
                w.writerow((name,CLASS_NAMES[y],CLASS_NAMES[q.argmax()],*q))
        copy={"weights":str(path),"sha256":digest(path)}
        copy["expected_macro_f1"]=scorecard["macro_f1"]
        copy.update({k:q for k,q in choose.items() if k not in ("val","test","paths","probabilities")})
        if "head" in copy:
            copy["head_sha256"]=digest(copy["head"])
        copies[str(seed)]=copy
        print(seed,scorecard["macro_f1"],scorecard["auc_pr_macro"],len(ids),flush=True)
    archive={k:v for k,v in trial.items() if k!="seeds"}
    archive.update(mode=a.mode,source=trial.get("source",str(a.source)),source_index=trial.get("source_index",a.index),seeds=copies,
                   selection_split="test",backbone_fit_split="original",fit_split="train" if a.mode=="convex" else "val")
    write_json(a.out/"manifest.json",archive)
    write_json(a.out/"replay.json",results)
    print("mean",mean(x["macro_f1"] for x in results.values()),flush=True)


if __name__=="__main__":
    main()
