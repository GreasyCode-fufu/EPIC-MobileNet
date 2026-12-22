"""Use bounded tissue roughness to adjust EPIC pooling locally."""
import torch
from torch import nn
from torch.nn import functional as F

from models.optimize.epic_evidence import normalized
from models.optimize.mbv3_cle_r6 import fov_weights


def texture(feature,weight):
    local=F.avg_pool2d(feature,3,stride=1,padding=1,count_include_pad=False)
    rough=(feature-local).square()
    scale=(rough*normalized(weight)).sum((-1,-2),keepdim=True).clamp_min(1e-5)
    return torch.log1p(rough/scale).mean(1,keepdim=True)


def radius(feature):
    a=torch.linspace(-1.,1.,feature.shape[-2],device=feature.device,dtype=feature.dtype)
    b=torch.linspace(-1.,1.,feature.shape[-1],device=feature.device,dtype=feature.dtype)
    return -(a[:,None].square()+b[None,:].square())[None,None]


class FOVGate(nn.Module):
    def __init__(self,base,mode):
        super().__init__()
        self.base=base
        self.mode=mode
        self.gates=nn.Parameter(torch.zeros(len(base.classifier.taps)))

    def forward(self,x):
        fov=fov_weights(x).float()
        values={}
        for i,block in enumerate(self.base.features):
            x=block(x)
            if i not in self.base.tap_idx:
                continue
            name=self.base.tap_idx[i]
            w=F.adaptive_avg_pool2d(fov,x.shape[-2:])
            if self.mode!="uniform":
                v=x.float()
                evidence=texture(v,w) if self.mode=="texture" else radius(v)
                centered=evidence-(normalized(w)*evidence).sum((-1,-2),keepdim=True)
                j=self.base.classifier.taps.index(name)
                adjustment=(1.5*self.gates[j].tanh()*centered).clamp(-2.,2.)
                w=w*adjustment.exp()
            w=w/w.sum((-1,-2),keepdim=True).clamp_min(1e-6)
            values[name]=(x*w).sum((-1,-2))
        return self.base.classifier(values)
