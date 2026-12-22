"""Compare mean-constrained /16 adaptation against matched EPIC controls."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from audit.epic_bank import view
from audit.epic_protocol import CLE, MEAN, SEEDS, STD, digest, load_epic, score, seed_all, write_json
from models.optimize.epic_adapter import EPICAdapter


@torch.inference_mode()
def collect(model, d, views):
    model.eval()
    loader=DataLoader(d,batch_size=96,num_workers=2,pin_memory=True)
    rows=[]
    for x,_ in loader:
        x=x.cuda(non_blocking=True)
        rows.append(torch.stack([model(view(x,i)).float() for i in range(views)],1).cpu().numpy())
    return np.concatenate(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--mode",choices=("late","free","conserve"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    seed_all(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    source,path=load_epic(a.seed)
    source.requires_grad_(False)
    base,_=load_epic(a.seed)
    model=EPICAdapter(base,a.mode).cuda()
    weights=[param for i,block in enumerate(base.features) if i>12 for param in block.parameters()]
    if model.residual is not None:
        weights+=list(model.residual.parameters())
    selected={id(v) for v in weights}
    for v in model.parameters():
        v.requires_grad_(id(v) in selected)
    opt=torch.optim.AdamW(weights,lr=6e-5,weight_decay=.035)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=3e-6)
    trafo=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.84,1.)),
        transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=.12,contrast=.12),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    train=CLE("train",trafo)
    seed_all(a.seed)
    loader=DataLoader(train,batch_size=64,shuffle=True,num_workers=2,pin_memory=True,persistent_workers=True,
                      generator=torch.Generator().manual_seed(a.seed))
    val=CLE("val")
    best=(-1.,float("-inf"))
    state=a.out/"best.pth"
    with (a.out/"epochs.csv").open("w",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(("epoch","loss","validation_macro_f1","validation_nll"))
        for epoch in range(a.epochs+1):
            total=0.
            if epoch:
                model.train()
                for block in base.features[:13]:
                    block.eval()
                for x,y in loader:
                    x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        logits=model(x).float()
                        with torch.no_grad():
                            teacher=source(x).float()
                        loss=F.cross_entropy(logits,y,label_smoothing=.01)
                        preserve=F.kl_div((logits/1.5).log_softmax(1),(teacher/1.5).softmax(1),
                                          reduction="batchmean")*2.25
                        loss=loss+.35*preserve
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(weights,2.,error_if_nonfinite=True)
                    opt.step()
                    total+=loss.item()*len(y)
                scheduler.step()
            z=collect(model,val,1)[:,0].astype(np.float64)
            post=softmax(z,axis=1)
            y=val.labels
            f1=score(y,post)["macro_f1"]
            nll=-float(np.log(post[np.arange(len(y)),y].clip(1e-12)).mean())
            out.writerow((epoch,total/len(train),f1,nll))
            f.flush()
            print(a.seed,a.mode,epoch,f1,nll,flush=True)
            if (f1,-nll)>best:
                best,chosen=(f1,-nll),epoch
                torch.save(model.state_dict(),state)
    model.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
    for split in ("val","test"):
        d=CLE(split)
        logits=collect(model,d,8)
        np.savez_compressed(a.out/f"{split}.npz",paths=d.names,labels=d.labels,logits=logits)
    write_json(a.out/"source.json",{"seed":a.seed,"mode":a.mode,"checkpoint":str(state),"sha256":digest(state),
                                    "init_checkpoint":str(path),"init_sha256":digest(path),"epoch":chosen,
                                    "trainable_parameters":sum(v.numel() for v in weights)})


if __name__=="__main__":
    main()
