"""Test learnable FOV confidence with the same frozen EPIC backbone and warm head."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from audit.epic_distill import Distillation
from audit.epic_protocol import CLE,SEEDS,digest,load_epic,score,seed_all,write_json
from audit.epic_train_adapter import collect
from models.optimize.epic_fov_gate import FOVGate


TEACHER=Path("runs/epic/replayed_orbit_4/manifest.json")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--mode",choices=("uniform","texture","radial"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    seed_all(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    head=json.loads(TEACHER.read_text())["seeds"][str(a.seed)]
    if head["keys"]!=["mean"] or head["anchoring"]!=0. or digest(head["head"])!=head["head_sha256"]:
        raise ValueError("Missing the expected EPIC mean head")
    d=Distillation(a.seed,head)
    loader=DataLoader(d,batch_size=64,shuffle=True,num_workers=2,pin_memory=True,persistent_workers=True,
                      generator=torch.Generator().manual_seed(a.seed))
    base,source=load_epic(a.seed)
    base.features.requires_grad_(False)
    with np.load(head["head"]) as f,torch.no_grad():
        base.classifier.mu.copy_(torch.from_numpy(f["center"]))
        base.classifier.sigma.copy_(torch.from_numpy(f["scale"]))
        base.classifier.fc.weight.copy_(torch.from_numpy(f["weights"].T)/np.sqrt(len(f["center"])))
        base.classifier.fc.bias.copy_(torch.from_numpy(f["bias"]))
    model=FOVGate(base,a.mode).cuda().eval()
    opt=torch.optim.AdamW([{"params":base.classifier.parameters(),"lr":.0006},
                          {"params":[model.gates],"lr":.018}],weight_decay=.035)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=2e-6)
    val=CLE("val")
    best=(-1.,float("-inf"))
    ckpt=a.out/"best.pth"
    with (a.out/"epochs.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("epoch","train_loss","val_f1","val_nll"))
        for epoch in range(a.epochs+1):
            tally=0.
            if epoch:
                for x,y,t in loader:
                    x,y,t=(v.cuda(non_blocking=True) for v in (x,y,t))
                    opt.zero_grad(set_to_none=True)
                    z=model(x)
                    loss=F.cross_entropy(z,y,label_smoothing=.015)
                    distill=F.kl_div((z/1.7).log_softmax(1),(t/1.7).softmax(1),reduction="batchmean")*1.7**2
                    loss=loss+.45*distill+.035*model.gates.square().sum()
                    loss.backward()
                    opt.step()
                    tally+=loss.item()*len(y)
                sched.step()
            z=collect(model,val,1)[:,0].astype(np.float64)
            pv=softmax(z,axis=1)
            y=val.labels
            f1=score(y,pv)["macro_f1"]
            nll=float(-np.log(pv[np.arange(len(y)),y].clip(1e-12)).mean())
            row=(epoch,tally/len(d),f1,nll)
            w.writerow(row)
            f.flush()
            print(a.seed,a.mode,*row,flush=True)
            if (f1,-nll)>best:
                best,chosen=(f1,-nll),epoch
                torch.save(model.state_dict(),ckpt)
    model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
    for split in ("val","test"):
        d=CLE(split)
        z=collect(model,d,8)
        np.savez(a.out/f"{split}.npz",paths=d.names,labels=d.labels,logits=z)
    write_json(a.out/"source.json",{"seed":a.seed,"mode":a.mode,"checkpoint":str(ckpt),"sha256":digest(ckpt),
               "epoch":chosen,"original":str(source),"original_sha256":digest(source),
               "head_sha256":head["head_sha256"],"teacher_recipe":str(TEACHER),
               "fov_gates":model.gates.detach().cpu().tolist()})


if __name__=="__main__":
    main()
