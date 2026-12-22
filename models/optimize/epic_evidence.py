"""Field-of-view moment and paired-difference statistics for EPIC-MobileNet."""
import torch
from torch import nn
from torch.nn import functional as F

from models.optimize.mbv3_cle_r6 import CVX_TAP_CH, fov_weights


KEYS = ("mean", "soft", "gap", "dispersion", "roughness", "radial")
EVIDENCE_TAPS = {"f6","f12","f16"}
MASK_KEYS = ("closed","ellipse","complete")
CROSS_KEYS = ("cross_covariance","cross_correlation","cross_uncentered","cross_means")


def normalized(w):
    total = w.sum((-1,-2),keepdim=True)
    return torch.where(total > 1e-7,w / total.clamp_min(1e-7),torch.ones_like(w)/(w.shape[-2]*w.shape[-1]))


def greyfield(x):
    mu = x.new_tensor((.485,.456,.406))[None,:,None,None]
    sd = x.new_tensor((.229,.224,.225))[None,:,None,None]
    gray = F.avg_pool2d((x*sd+mu).mean(1,keepdim=True),4)
    smooth = F.avg_pool2d(gray,3,stride=1,padding=1,count_include_pad=False)
    return smooth


def fov_completion(hard):
    """Fill local holes, and estimate a bounded elliptical field from mask moments."""
    b,_,height,width=hard.shape
    x=torch.linspace(-1.,1.,width,device=hard.device,dtype=hard.dtype).view(1,1,1,width)
    y=torch.linspace(-1.,1.,height,device=hard.device,dtype=hard.dtype).view(1,1,height,1)
    w=normalized(hard)
    dx=x-(x*w).sum((-1,-2),keepdim=True)
    dy=y-(y*w).sum((-1,-2),keepdim=True)
    xx=(dx.square()*w).sum((-1,-2),keepdim=True)+.006
    yy=(dy.square()*w).sum((-1,-2),keepdim=True)+.006
    xy=(dx*dy*w).sum((-1,-2),keepdim=True)
    distance=(yy*dx.square()+xx*dy.square()-2.*xy*dx*dy)/(xx*yy-xy.square()).clamp_min(1e-6)
    ellipse=(1.25-.25*distance).clamp(0.,1.)
    closed=-F.max_pool2d(-F.max_pool2d(hard,5,1,2),5,1,2)
    area=hard.mean((-1,-2),keepdim=True)
    valid=(area>.28)&(area<.90)
    refined=torch.where(valid,ellipse,hard)
    complete=torch.maximum(hard,.8*torch.minimum(refined,closed))
    return {"closed":closed,"ellipse":refined,"complete":complete}


def paired_variation(feature, w):
    """Masked semivariance with pair support confined to the tissue field."""
    rows = (w[:,:,1:,:]*w[:,:,:-1,:]).sqrt()
    cols = (w[:,:,:,1:]*w[:,:,:,:-1]).sqrt()
    dy = feature[:,:,1:,:]-feature[:,:,:-1,:]
    dx = feature[:,:,:,1:]-feature[:,:,:,:-1]
    energy = (dy.square()*rows).sum((-1,-2))+(dx.square()*cols).sum((-1,-2))
    pairs = rows.sum((-1,-2))+cols.sum((-1,-2))
    return (.5*energy/pairs.clamp_min(1e-6)).clamp_min(0.)


def paired_scales(x,y,w):
    """Compare aligned feature fluctuations inside the same CLE tissue footprint."""
    b,_,h,k=y.shape
    x=F.adaptive_avg_pool2d(x,(h,k)).flatten(2)
    y=y.flatten(2)
    w=normalized(F.adaptive_avg_pool2d(w,(h,k))).flatten(2)
    xm=(x*w).sum(-1,keepdim=True)
    ym=(y*w).sum(-1,keepdim=True)
    a=x-xm
    c=y-ym
    v=(a*w)@c.transpose(1,2)
    scale=((a.square()*w).sum(-1)[:,:,None]*(c.square()*w).sum(-1)[:,None,:]+.002).sqrt()
    means=xm@ym.transpose(1,2)
    return dict(cross_covariance=v.flatten(1),cross_correlation=(v/scale).flatten(1),
                cross_uncentered=(v+means).flatten(1),cross_means=means.flatten(1))


class Evidence(nn.Module):
    def __init__(self, epic, joint=False):
        super().__init__()
        self.epic = epic
        if joint:
            g=torch.Generator().manual_seed(420)
            for name in sorted(EVIDENCE_TAPS):
                basis=torch.linalg.qr(torch.randn(CVX_TAP_CH[name],12,generator=g)).Q.T.contiguous()
                self.register_buffer(f"basis_{name}",basis[:,:,None,None],persistent=False)

    def forward(self, x, keys=KEYS):
        hard = fov_weights(x)
        soft = (.5+(greyfield(x)-.03)/.055).clamp(0,1) if "soft" in keys else None
        completed=fov_completion(hard) if any(k in keys for k in MASK_KEYS) else {}
        taps = {}
        joint=any(k in keys for k in CROSS_KEYS)
        compressed={}
        for i, block in enumerate(self.epic.features):
            x = block(x)
            if i not in self.epic.tap_idx:
                continue
            name = self.epic.tap_idx[i]
            w = F.adaptive_avg_pool2d(hard,x.shape[-2:])
            old = w / w.sum((-1,-2),keepdim=True).clamp_min(1e-6)
            mean = (x*old).sum((-1,-2))
            values = {"mean":mean}
            for key,m in completed.items():
                if key in keys:
                    tw=normalized(F.adaptive_avg_pool2d(m,x.shape[-2:]))
                    values[key]=(x*tw).sum((-1,-2))
            if "gap" in keys:
                values["gap"] = x.mean((-1,-2))
            if soft is not None:
                sw = normalized(F.adaptive_avg_pool2d(soft,x.shape[-2:]))
                values["soft"] = (x*sw).sum((-1,-2))
            if name in EVIDENCE_TAPS:
                if joint:
                    compressed[name]=F.conv2d(x,getattr(self,f"basis_{name}"))
                if "dispersion" in keys:
                    n = normalized(w)
                    second = ((x-mean[:,:,None,None]).square()*n).sum((-1,-2))
                    values["dispersion"] = (second+1e-5).sqrt()
                if "roughness" in keys:
                    values["roughness"] = (paired_variation(x,w)+1e-5).sqrt()
                if "radial" in keys:
                    h,b = x.shape[-2:]
                    gy = torch.linspace(-1.,1.,h,device=x.device,dtype=x.dtype)[:,None]
                    gx = torch.linspace(-1.,1.,b,device=x.device,dtype=x.dtype)[None,:]
                    radius = gx.square()+gy.square()
                    inner = normalized(w*(1-radius).clamp(0,1))
                    values["radial"] = (x*(inner-normalized(w))).sum((-1,-2))
            taps[name] = values
        ordered = self.epic.classifier.taps
        output = {k:torch.cat([taps[t][k] for t in ordered if k in taps[t]],1)
                  for k in keys if k not in CROSS_KEYS}
        if joint:
            stats=[paired_scales(compressed[a],compressed[b],hard)
                   for a,b in (("f6","f12"),("f12","f16"))]
            output.update({k:torch.cat([r[k] for r in stats],1) for k in CROSS_KEYS if k in keys})
        output["original"] = self.epic.classifier({k:v["mean"] for k,v in taps.items()})
        return output
