"""Brief CPU supplement: native-view mean heads and flat-calibrated eta3.2 head."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from audit.epic_calibration import change, fit as cal_fit
from audit.epic_convex import design, transform

F=Path("SCI_Ablation_CLE/formal"); OUT=Path("SCI_Ablation_CLE/supplement")
SEEDS=range(42,47); D4=tuple(range(8))
EXISTING={"C":"mean_eta0_d4","D":"mean_eta3.2_d4","H":"full(\u6821\u51c6combo)"}
CONFIGS=("C","D","H","eta0_native","eta3.2_native","eta3.2_d4_calibrated")
METRICS=("macro_f1","accuracy","malignant_recall","nll","brier")
DESC={"C":"existing mean_eta0 D4","D":"existing mean_eta3.2 D4","H":"existing full calibrated combo",
      "eta0_native":"mean_eta0 head, native view 0 (original image)",
      "eta3.2_native":"mean_eta3.2 head, native view 0 (original image)",
      "eta3.2_d4_calibrated":"mean_eta3.2 D4 head, val-only flat calibration"}

def bank(seed,split):
    with np.load(F/"cache"/str(seed)/f"{split}.npz") as z: return {k:z[k] for k in ("mean","paths","labels")}
def head(seed,name):
    with np.load(F/"seeds"/f"seed{seed}"/"heads"/f"{name}.npz") as z: return {k:z[k] for k in ("center","scale","weights","bias")}
def historical(seed):
    g={}
    with (F/"seeds"/f"seed{seed}"/"predictions.csv").open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("val","test"):
                g.setdefault((r["split"],r["method"]),[]).append((r["path"],int(r["target"]),[float(r["prob_0"]),float(r["prob_1"]),float(r["prob_2"])]))
    return {k:{"paths":np.array([x[0] for x in v]),"labels":np.array([x[1] for x in v]),"probs":np.array([x[2] for x in v],dtype=np.float64)} for k,v in g.items()}
def history(hist,split,method,data):
    row=hist[(split,method)]
    if not (np.array_equal(row["paths"],data["paths"]) and np.array_equal(row["labels"],data["labels"])):
        raise ValueError(f"Historical paths/labels differ: split={split} method={method}")
    return row["probs"]
def replay(data,params,views):
    x=transform(design(data,["mean"],views),params["center"],params["scale"])
    return softmax(x@params["weights"]+params["bias"],axis=1)
def score(y,p):
    pred=p.argmax(1); cm=np.bincount(y*3+pred,minlength=9).reshape(3,3); denom=cm.sum(0)+cm.sum(1)
    return {"macro_f1":float(np.divide(2*cm.diagonal(),denom,out=np.zeros(3),where=denom>0).mean()),
            "accuracy":float((y==pred).mean()),"malignant_recall":float(cm[1,1]/cm[1].sum()),
            "nll":float(-np.log(p[np.arange(len(y)),y].clip(1e-12)).mean()),
            "brier":float(((p-np.eye(3)[y])**2).sum(1).mean())}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pr,mr,dr,ds,cr=[],[],[],[],[]
    S={"seeds":list(SEEDS),"existing":EXISTING,"new_configs":list(CONFIGS[3:]),"descriptions":DESC,
       "calibration":{"family":"flat","bonus":.22,"balance":0.,"penalty":.04,"fit_split":"val"},
       "replay_verification":{},"metrics":{},"disagreement":{}}
    for seed in SEEDS:
        val,test=bank(seed,"val"),bank(seed,"test"); h0,h3=head(seed,"mean_eta0"),head(seed,"mean_eta3.2"); hist=historical(seed)
        ver={}
        for split,data in (("val",val),("test",test)):
            ver[split]={}
            for name,p in (("mean_eta0",h0),("mean_eta3.2",h3)):
                q=replay(data,p,D4); ref=history(hist,split,EXISTING["C" if name=="mean_eta0" else "D"],data)
                delta=float(np.max(np.abs(q-ref)))
                if delta>1e-6 or not np.array_equal(q.argmax(1),ref.argmax(1)):
                    raise ValueError(f"Replay mismatch seed={seed} split={split} head={name}: {delta}")
                ver[split][name]=delta
        S["replay_verification"][str(seed)]=ver
        w=cal_fit(replay(val,h3,D4),val["labels"].astype(np.int64),np.ones(len(val["labels"])),"flat",.22,0.,.04)
        S["calibration"][str(seed)]=list(map(float,w)); cr.append((seed,"flat",.22,0.,.04,"val",*map(float,w)))
        y=test["labels"].astype(np.int64); paths=[str(x) for x in test["paths"].tolist()]
        probs={"C":history(hist,"test",EXISTING["C"],test),"D":history(hist,"test",EXISTING["D"],test),
               "H":history(hist,"test",EXISTING["H"],test),"eta0_native":replay(test,h0,(0,)),
               "eta3.2_native":replay(test,h3,(0,)),"eta3.2_d4_calibrated":change(replay(test,h3,D4),w,"flat")}
        S["metrics"][str(seed)]={}
        for cfg,p in probs.items():
            S["metrics"][str(seed)][cfg]=score(y,p)
            mr.append((seed,cfg,DESC[cfg],*(S["metrics"][str(seed)][cfg][k] for k in METRICS)))
            pr.extend((seed,cfg,path,int(y[i]),int(p[i].argmax()),float(p[i,0]),float(p[i,1]),float(p[i,2])) for i,path in enumerate(paths))
        a0=np.stack([replay(test,h0,(v,)).argmax(1) for v in D4],axis=1)
        a3=np.stack([replay(test,h3,(v,)).argmax(1) for v in D4],axis=1)
        d0=(a0!=a0[:,:1]).any(1)
        d3=(a3!=a3[:,:1]).any(1)
        acc0=(a0==y[:,None]).mean(1); acc3=(a3==y[:,None]).mean(1)
        S["disagreement"][str(seed)]={"eta0_disagreement":float(d0.mean()),
            "eta3.2_disagreement":float(d3.mean()),
            "eta0_single_view_accuracy":float(acc0.mean()),"eta3.2_single_view_accuracy":float(acc3.mean()),
            "eta0_per_view_accuracy":(a0==y[:,None]).mean(0).tolist(),"eta3.2_per_view_accuracy":(a3==y[:,None]).mean(0).tolist()}
        dr.extend((seed,path,int(y[i]),int(d0[i]),int(d3[i]),float(acc0[i]),float(acc3[i])) for i,path in enumerate(paths))
        ds.append((seed,d0.mean(),d3.mean(),acc0.mean(),acc3.mean()))
        print(f"seed={seed} max_delta={max(max(v.values()) for v in ver.values()):.2e} adjustment={np.round(w,6).tolist()}",flush=True)
    def dump(name,header,rows):
        with (OUT/name).open("w",newline="",encoding="utf-8") as f:
            wr=csv.writer(f,lineterminator="\n"); wr.writerow(header); wr.writerows(rows)
    dump("test_probabilities.csv",("seed","config","path","target","prediction","prob_0","prob_1","prob_2"),pr)
    dump("metrics.csv",("seed","config","description",*METRICS),mr)
    fields=("eta0_disagreement","eta3.2_disagreement","eta0_single_view_accuracy","eta3.2_single_view_accuracy")
    dump("disagreement.csv",("seed","path","target",*fields),dr)
    dump("disagreement_summary.csv",("seed",*fields),ds)
    dump("calibration.csv",("seed","family","bonus","balance","penalty","fit_split","adjustment_0","adjustment_1","adjustment_2"),cr)
    mean={c:{k:{"mean":float(np.mean([S["metrics"][str(s)][c][k] for s in SEEDS])),"sample_sd":float(np.std([S["metrics"][str(s)][c][k] for s in SEEDS],ddof=1))} for k in METRICS} for c in CONFIGS}
    S["metrics_mean_sd"]=mean
    S["disagreement_mean"]={k:float(np.mean([S["disagreement"][str(s)][k] for s in SEEDS])) for k in S["disagreement"]["42"] if not isinstance(S["disagreement"]["42"][k],list)}
    lines=["# EPIC CLE supplement (test, seeds 42-46)","","| config | macro-F1 | accuracy | malignant recall | NLL | Brier |","|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {c} | "+" | ".join(f"{mean[c][k]['mean']:.4f} +/- {mean[c][k]['sample_sd']:.4f}" for k in METRICS)+" |" for c in CONFIGS]
    dm=S["disagreement_mean"]; md=max(d for v in S["replay_verification"].values() for sp in v.values() for d in sp.values())
    lines += ["",f"Replay max |replayed-historical| = {md:.3e}",
              "Within-head D4 disagreement (eta0 / eta3.2), then mean view accuracy (eta0 / eta3.2) = "+" / ".join(f"{dm[k]:.4f}" for k in fields),
              "Calibration adjustments: "+"; ".join(f"{s}:{np.round(v,6).tolist()}" for s,v in S["calibration"].items() if s.isdigit())]
    (OUT/"summary.json").write_text(json.dumps(S,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True); print(f"wrote {OUT}",flush=True)
if __name__=="__main__": main()
