"""Supervision only. None of these functions change reward, advantages or actions."""
import numpy as np
import torch as t
from torch.nn import functional as F

PAIR_NAMES=('lateral','vertical','speed','yaw')
# 9x4 actions, 9x4 labels, 2 horizon masks, 3 current target labels, 4x2 rank weights
AUX_WIDTH=85
DEFAULT_WEIGHTS=dict(collision=.1, tracking=.1, position=.1, visibility=.1, ranking=.1)


def legal_holds(states,actions):
    """Exclude nominal no-contact labels censored by leaving the flight volume."""
    pose=states.reshape(-1,85)[:,:4]
    a=actions.reshape(-1,9,4).astype(np.float64)
    z=pose[:,None,None,3]+.8*a[:,:,None,3]*np.array([.5,1.])
    legal=(z>=1.3)&(z<=4.7)
    # No horizontal crossing is possible farther than max speed * 1 s.
    mask=np.abs(pose[:,:2]).max(1)>49.5-np.hypot(1.5,1.)
    if mask.any():
        now=pose[mask,None,None,:]
        f,left,w,_=np.moveaxis(a[mask,:,None,:],-1,0)
        dt=np.arange(1,21)*.05
        half=1.5*w*dt/2.
        step=dt*np.sinc(half/np.pi)
        c=np.cos(now[...,2]+half)
        s=np.sin(now[...,2]+half)
        x=now[...,0]+step*(.75*(f+1.)*c-left*s)
        y=now[...,1]+step*(.75*(f+1.)*s+left*c)
        inside=np.maximum(abs(x),abs(y))<=49.5
        legal[mask]&=np.stack([inside[:,:,:10].all(2),inside.all(2)],-1)
    return legal


def ranking_targets(y,ok,legal):
    """Signed importance weights balanced over observed axis, horizon and sign.
    Positive = first is dangerous. Weighting only affects the pairwise loss.
    """
    hits=y[:,:,:2]
    valid=ok[:,None,:] & (legal | (hits>0))
    diff=(hits[:,1::2]-hits[:,2::2])*(valid[:,1::2]&valid[:,2::2])
    counts=np.stack([(diff>0).sum(0),(diff<0).sum(0)],-1)
    groups=max(int((counts>0).sum()),1)
    scale=len(diff)/(groups*np.maximum(counts,1))
    out=np.where(diff>0,scale[:,:,0],-scale[:,:,1])*(diff!=0)
    return out.astype(np.float32),counts


def rank_loss(logits,weights,mask):
    dif=logits[:,1::2,:2]-logits[:,2::2,:2]
    w=weights*mask[:,None,None]
    return (F.softplus(-dif*w.sign())*w.abs()).sum()/mask.sum().clamp_min(1)


def target_losses(xy,vis_logits,heat,coords,labels,mask):
    """Gaussian spatial KL + coordinate regression only on visible frames."""
    visible=labels[:,2]*mask
    loc=labels[:,:2]
    vis=F.binary_cross_entropy_with_logits(vis_logits.flatten(),labels[:,2],reduction='none')
    vis=(vis*mask).sum()/mask.sum().clamp_min(1)
    dist=(coords[None,:,:]-loc[:,None,:]).square().sum(-1)
    target=t.softmax(-dist/(2*(2/25)**2),dim=1)
    heat_kl=F.kl_div(F.log_softmax(heat,dim=1),target,reduction='none').sum(1)
    xy_loss=F.smooth_l1_loss(xy,loc,reduction='none').sum(1)
    pos=((heat_kl+xy_loss)*visible).sum()/visible.sum().clamp_min(1)
    return pos,vis


def supervised_losses(policy,aligned,mask):
    ht,maps,xy,vis,heat=policy.context
    actions=aligned[:,:36].reshape(-1,9,4)
    labels=aligned[:,36:72].reshape(-1,9,4)
    valid=aligned[:,None,72:74]*mask[:,None,None]
    pos_label=aligned[:,74:77]
    weights=aligned[:,77:].reshape(-1,4,2)
    # All PPO epochs use the original rollout candidates for teacher labels.
    logits,_,_=policy.reader(ht.detach(),maps,actions)
    denom=(9*valid.sum()).clamp_min(1.)
    ce=F.binary_cross_entropy_with_logits(logits[:,:,:2],labels[:,:,:2],reduction='none')
    col=(ce*valid).sum()/denom
    tr=((logits[:,:,2:].sigmoid()-labels[:,:,2:]).square()*valid).sum()/denom
    pos,seen=target_losses(xy,vis,heat,policy.target.coords,pos_label,mask)
    rank=rank_loss(logits,weights*aligned[:,None,72:74],mask)
    return dict(collision=col,tracking=tr,position=pos,visibility=seen,ranking=rank)
