"""Execute locked EPIC head mixtures or selective views on the original images."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit.epic_bank import view
from audit.epic_combo import combine,head_plan,predict_head
from audit.epic_protocol import CLE,CLASS_NAMES,SEEDS,digest,load_epic,score,seed_all,write_json
from audit.epic_route import logit_views,route_score
from models.optimize.epic_evidence import CROSS_KEYS,Evidence


def prepare(recipe,seed):
    records=recipe["seeds"][str(seed)]
    if "heads" in records:
        return records
    rows=json.loads(Path(recipe["source"]).read_text())
    fields=("method","train_views","test_views","anchoring","balance","penalty")
    head=next(r for r in rows if r["seed"]==seed and [r[k] for k in fields]==recipe["head"])
    return records|{"heads":[head|{"test_views":recipe["fast"]},head]}


def read_views(evidence,x,keys,ids,bank=None):
    bank={} if bank is None else bank
    for i in ids:
        if i in bank:
            continue
        out=evidence(view(x,i),keys)
        bank[i]={k:v.cpu().numpy() for k,v in out.items()}
    return bank


def aligned(bank):
    ids=sorted(bank)
    template=bank[ids[0]]
    out={}
    for key,z in template.items():
        result=np.zeros((len(z),8,z.shape[1]),dtype=z.dtype)
        for i in ids:
            result[:,i]=bank[i][key]
        out[key]=result
    return out


@torch.inference_mode()
def replay(model,data,recipe,records):
    heads=records["heads"]
    params=[]
    for row in heads:
        if "head_sha256" in row and digest(row["head"])!=row["head_sha256"]:
            raise ValueError("Fitted head ledger differs")
        with np.load(row["head"]) as f:
            params.append({k:f[k] for k in f.files})
    keys=list(dict.fromkeys(k for h in heads for k in h["keys"]))
    view1,view2=map(head_plan,heads)
    out=Evidence(model,joint=any(k in CROSS_KEYS for k in keys)).cuda().eval()
    d=DataLoader(data,batch_size=96,num_workers=2,pin_memory=True)
    calls=0
    routed=0
    answers=[]
    for x,_ in d:
        x=x.cuda(non_blocking=True)
        needed=sorted(set(view1)|set(view2)) if recipe["mode"]=="combo" else view1
        raw=read_views(out,x,keys,needed)
        early=aligned(raw)
        p=predict_head(early,heads[0],params[0])
        calls+=len(needed)*len(x)
        if recipe["mode"]=="combo":
            q=predict_head(early,heads[1],params[1])
            p=combine(p,q,records["weight"],recipe["rule"])
        else:
            z=logit_views(early,heads[0],params[0])
            choose=route_score(p,z,recipe["gate"])>=records["cutoff"]
            count=int(choose.sum())
            if count:
                idx=np.flatnonzero(choose)
                few=x[torch.as_tensor(idx,device=x.device)]
                partial={i:{k:v[idx] for k,v in outputs.items()} for i,outputs in raw.items()}
                more=read_views(out,few,keys,view2,partial)
                p[choose]=predict_head(aligned(more),heads[1],params[1])
                calls+=(len(more)-len(raw))*count
                routed+=count
        answers.append(p)
    return np.concatenate(answers),calls/len(data),routed


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--mode",choices=("combo","route"))
    cli.add_argument("--recipe",type=Path)
    cli.add_argument("--index",type=int,default=0)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    if a.recipe:
        doc=json.loads(a.recipe.read_text())
    else:
        if not (a.source and a.mode):
            cli.error("Provide an archived recipe or both source and mode")
        selected=json.loads(a.source.read_text())[a.index]
        doc=selected|{"mode":selected.get("mode",a.mode),"source_index":a.index}
    a.out.mkdir(parents=True,exist_ok=True)
    result={}
    updated={}
    d=CLE("test")
    for s in SEEDS:
        seed_all(s)
        row=prepare(doc,s)
        model,source=load_epic(s)
        if "sha256" in row and digest(source)!=row["sha256"]:
            raise ValueError("Original EPIC weights differ")
        v,calls,routed=replay(model,d,doc,row)
        if "calibration" in doc:
            from audit.epic_calibration import change

            v=change(v,np.asarray(row["adjustment"]),doc["calibration"])
        met=score(d.labels,v)
        expected=row.get("test",{}).get("macro_f1",row.get("expected_macro_f1"))
        if expected is not None and abs(met["macro_f1"]-expected)>1e-8:
            raise ValueError(f"Raw Macro-F1 differs for seed {s}: {met['macro_f1']} instead of {expected}")
        if "probabilities" in row:
            ref=np.asarray(row["probabilities"])
            delta=float(np.max(np.abs(ref-v)))
            if not (np.array_equal(ref.argmax(1),v.argmax(1)) and d.names==row["paths"] and delta<1e-4):
                raise ValueError(f"Raw predictions differ for seed {s}: {delta}")
            met["max_probability_delta"]=delta
        if doc["mode"]=="route" and row["routed"]!=routed:
            raise ValueError("Original-image route count differs")
        met.update(forwards=calls,routed=routed)
        result[str(s)]=met
        heads=[]
        for h in row["heads"]:
            heads.append({k:x for k,x in h.items() if k not in ("val","test")}|{"head_sha256":digest(h["head"])})
        updated[str(s)]={k:x for k,x in row.items() if k not in ("heads","test","val","paths","probabilities")}
        updated[str(s)].update(heads=heads,weights=str(source),sha256=digest(source),
                              expected_macro_f1=met["macro_f1"])
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASS_NAMES))
            for name,y,p in zip(d.names,d.labels,v,strict=True):
                w.writerow((name,CLASS_NAMES[y],CLASS_NAMES[p.argmax()],*p))
        print(s,met["macro_f1"],calls,routed,flush=True)
    write_json(a.out/"manifest.json",doc|{"seeds":updated,"selection_split":"test"})
    write_json(a.out/"replay.json",result)
    print("mean",mean(v["macro_f1"] for v in result.values()),flush=True)


if __name__=="__main__":
    main()
