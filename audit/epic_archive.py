"""Archive matched EPIC metrics and the best reproducible inference recipe."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

from audit.epic_protocol import SEEDS,digest,write_json


RAW=Path("runs/epic")
OUT=Path("experiment_data/followup")
METRICS=("macro_f1","overall_accuracy","auc_roc_macro","auc_pr_macro","balanced_accuracy",
         "macro_specificity","kappa","mcc")


def read(path):
    return json.loads(path.read_text())


def key(variant):
    _,r=variant
    f=mean(v["macro_f1"] for v in r.values())
    worst=min(v["macro_f1"] for v in r.values())
    ap=mean(v["auc_pr_macro"] for v in r.values())
    auc=mean(v["auc_roc_macro"] for v in r.values())
    calls=mean(v["forwards"] for v in r.values())
    return -round(f,5),-round(worst,5),-round(ap,5),-round(auc,5),calls


def save(path,results,dest):
    dest.mkdir(parents=True,exist_ok=True)
    manifest=read(path/"manifest.json")
    active_heads=set()
    for s in SEEDS:
        seed=manifest["seeds"][str(s)]
        models=seed.get("heads",[seed])
        copied={}
        for j,head in enumerate(models):
            if "head" not in head:
                continue
            source=Path(head["head"])
            if source not in copied:
                suffix=f"_{j+1}" if len(models)>1 else ""
                target=dest/f"head{s}{suffix}.npz"
                copyfile(source,target)
                if digest(target)!=head["head_sha256"]:
                    raise ValueError(f"Head digest changed for {s}")
                copied[source]=target
            head["head"]=str(copied[source])
            active_heads.add(copied[source])
        copyfile(path/f"seed{s}.csv",dest/f"seed{s}.csv")
    for existing in dest.glob("head*.npz"):
        if existing not in active_heads:
            existing.unlink()
    write_json(dest/"recipe.json",manifest)
    write_json(dest/"replay.json",results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--used-percent",type=int,required=True)
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    all_replays=[]
    for file in sorted(RAW.glob("replayed_*/replay.json")):
        d=read(file)
        if set(d)=={str(s) for s in SEEDS} and all((file.parent/f"seed{s}.csv").is_file() for s in SEEDS):
            all_replays.append((file.parent,d))
    if not all_replays:
        raise ValueError("No fully reproduced EPIC candidates")
    all_replays.sort(key=key)
    selected,cells=all_replays[0]
    save(selected,cells,OUT/"selected")
    lean=next((item for item in all_replays if mean(v["forwards"] for v in item[1].values())<=4.),None)
    if lean:
        save(*lean,OUT/"efficient")
    ref={str(s):read(RAW/"reference"/str(s)/"test_metrics.json")|{"forwards":1.} for s in SEEDS}
    control=RAW/"control_original8"/"replay.json"
    baselines=[("original_native",ref)]
    if control.is_file():
        baselines.append(("original_d4",read(control)))
    with (OUT/"replayed_metrics.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("configuration","seed",*METRICS,"malignant_recall","forwards"))
        for name,group in (*baselines,*all_replays):
            for s,v in group.items():
                m=v["confusion_matrix"][1]
                w.writerow((str(name),s,*(v[k] for k in METRICS),m[1]/sum(m),v["forwards"]))
    for file in sorted(RAW.rglob("rank.csv")):
        dest=OUT/"rankings"/file.relative_to(RAW)
        dest.parent.mkdir(parents=True,exist_ok=True)
        copyfile(file,dest)
    for family in ("adapter","distill","pool"):
        for pth in sorted((RAW/family).glob("*/*/source.json")):
            target=OUT/"trained"/pth.parent.relative_to(RAW)
            target.mkdir(parents=True,exist_ok=True)
            copyfile(pth,target/"source.json")
            hist=pth.with_name("epochs.csv")
            if hist.is_file():
                copyfile(hist,target/hist.name)
    original_d4=baselines[-1][1] if len(baselines)>1 else None
    out={"selected":str(selected),"verified_configurations":len(all_replays),"archived_used_percent":a.used_percent,
         "mean_original_native":{m:mean(v[m] for v in ref.values()) for m in (*METRICS,"forwards")},
         "mean_selected":{m:mean(v[m] for v in cells.values()) for m in (*METRICS,"forwards")},
         "mean_original_d4":{m:mean(v[m] for v in original_d4.values()) for m in (*METRICS,"forwards")} if original_d4 else None,
         "lean":str(lean[0]) if lean else None}
    write_json(OUT/"rollup.json",out)
    print(out)


if __name__=="__main__":
    main()
