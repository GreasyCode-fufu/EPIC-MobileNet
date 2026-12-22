"""Adapt downstream features while conserving the FOV mean at the /16 tap."""
import torch
from torch import nn
from torch.nn import functional as F

from models.optimize.epic_evidence import normalized
from models.optimize.mbv3_cle_r6 import fov_weights


class LocalResidual(nn.Module):
    def __init__(self, channels=112, width=24):
        super().__init__()
        self.down = nn.Conv2d(channels,width,1,bias=False)
        self.local = nn.Conv2d(width,width,3,padding=1,groups=width,bias=False)
        self.up = nn.Conv2d(width,channels,1,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.up(F.silu(self.local(self.down(x))))


class EPICAdapter(nn.Module):
    def __init__(self,base,mode):
        super().__init__()
        self.base=base
        self.mode=mode
        self.residual=LocalResidual() if mode!="late" else None

    def forward(self,x):
        fov=fov_weights(x)
        taps={}
        for i, block in enumerate(self.base.features):
            x=block(x)
            if i not in self.base.tap_idx:
                continue
            w=F.adaptive_avg_pool2d(fov,x.shape[-2:])
            if i==12 and self.residual is not None:
                detail=self.residual(x).float()
                if self.mode=="conserve":
                    detail=detail-(detail*normalized(w.float())).sum((-1,-2),keepdim=True)
                x=x+detail.to(x.dtype)
            w=w/w.sum((-1,-2),keepdim=True).clamp_min(1e-6)
            taps[self.base.tap_idx[i]]=(x*w).sum((-1,-2))
        return self.base.classifier(taps)
