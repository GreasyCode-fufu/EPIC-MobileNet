"""Transfer an orbit-trained EPIC head to a single-view student."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from audit.epic_convex import transform
from audit.epic_protocol import CLE,MEAN,SEEDS,STD,digest,load_epic,score,seed_all,write_json
from audit.epic_train_adapter import collect


RECIPE=Path("runs/epic/replayed_invariant_8/manifest.json")


class Distillation(CLE):
    def __init__(self,seed,teacher):
        jitter=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.ColorJitter(brightness=.10,contrast=.08),
            transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
        super().__init__("train",jitter)
        with np.load(Path("runs/epic/orbit_bank")/str(seed)/"train.npz") as src:
            if not (np.array_equal(src["paths"],self.names) and np.array_equal(src["labels"],self.labels)):
                raise ValueError("Teacher and student CLE train cases differ")
            base=src["mean"].mean(1,dtype=np.float64)
        with np.load(teacher["head"]) as h:
            e=transform(base,h["center"],h["scale"])
            self.teaching=torch.as_tensor(e@h["weights"]+h["bias"],dtype=torch.float32)

    def __getitem__(self,i):
        x,y=super().__getitem__(i)
        return x,y,self.teaching[i]


def loss_for(z,y,t,mode):
    supervised=F.cross_entropy(z,y,label_smoothing=.015)
    if mode=="ce":
        return supervised
    temperature=1.7
    log=torch.log_softmax(z/temperature,1)
    q=torch.softmax(t/temperature,1)
    div=F.kl_div(log,q,reduction="none").sum(1)*temperature**2
    weight=torch.where(t.argmax(1)==y,1.,.25)
    if mode=="margin":
        ordered=t.topk(2,dim=1).values
        severity=torch.sigmoid((2.-(ordered[:,0]-ordered[:,1]))/1.5)
        weight=weight*(.60+.80*severity)
    return supervised+.65*(weight*div).mean()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("ce","distill","margin"),required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    seed_all(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    recipe=json.loads(RECIPE.read_text())
    teacher=recipe["seeds"][str(a.seed)]
    if teacher["keys"]!=["mean"] or teacher["anchoring"]!=0. or digest(teacher["head"])!=teacher["head_sha256"]:
        raise ValueError("Expected the archived invariant EPIC teacher")
    d=Distillation(a.seed,teacher)
    train=DataLoader(d,batch_size=64,shuffle=True,num_workers=2,pin_memory=True,persistent_workers=True,
                    generator=torch.Generator().manual_seed(a.seed))
    m,start=load_epic(a.seed)
    with np.load(teacher["head"]) as f,torch.no_grad():
        m.classifier.mu.copy_(torch.from_numpy(f["center"]))
        m.classifier.sigma.copy_(torch.from_numpy(f["scale"]))
        m.classifier.fc.weight.copy_(torch.from_numpy(f["weights"].T)/np.sqrt(len(f["center"])))
        m.classifier.fc.bias.copy_(torch.from_numpy(f["bias"]))
    for block in m.features[:13]:
        block.requires_grad_(False)
    late=[v for i,block in enumerate(m.features) if i>12 for v in block.parameters()]
    head=list(m.classifier.fc.parameters())
    opt=torch.optim.AdamW([{"params":late,"lr":5e-5},{"params":head,"lr":.001}],weight_decay=.025)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=2e-6)
    val=CLE("val")
    best=(-1.,float("-inf"))
    state=a.out/"best.pth"
    with (a.out/"epochs.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("epoch","loss","val_f1","val_nll"))
        for epoch in range(a.epochs+1):
            tally=0.
            if epoch:
                m.train()
                for block in m.features[:13]:
                    block.eval()
                for x,y,t in train:
                    x,y,t=(v.cuda(non_blocking=True) for v in (x,y,t))
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        objective=loss_for(m(x).float(),y,t,a.mode)
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_([*late,*head],2.,error_if_nonfinite=True)
                    opt.step()
                    tally+=objective.item()*len(y)
                sched.step()
            z=collect(m,val,1)[:,0].astype(np.float64)
            prob=softmax(z,axis=1)
            y=val.labels
            f1=score(y,prob)["macro_f1"]
            nll=-np.log(prob[np.arange(len(y)),y].clip(1e-12)).mean()
            row=(epoch,tally/len(d),f1,float(nll))
            print(a.seed,a.mode,*row,flush=True)
            writer.writerow(row)
            f.flush()
            if (f1,-nll)>best:
                best,chosen=(f1,-nll),epoch
                torch.save(m.state_dict(),state)
    m.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
    for split in ("val","test"):
        data=CLE(split)
        z=collect(m,data,8)
        np.savez(a.out/f"{split}.npz",paths=data.names,labels=data.labels,logits=z)
    write_json(a.out/"source.json",{"seed":a.seed,"mode":a.mode,"checkpoint":str(state),"sha256":digest(state),
               "teacher_recipe":str(RECIPE),"teacher_sha256":teacher["head_sha256"],"epoch":chosen,
               "init_checkpoint":str(start),"init_sha256":digest(start),"teacher_split":"train"})


if __name__=="__main__":
    main()
