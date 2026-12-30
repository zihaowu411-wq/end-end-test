"""Analytical invariants. No optimizer, model, simulation or parameter updates."""
import math,numpy as np, torch as t
from geometry_s1 import generate_labels
from auxiliary_s1 import rank_loss,ranking_targets,legal_holds,target_losses
from world_s1 import camera_label
from policy_s1 import grid,OFFSETS


def probe():
    assert np.allclose(camera_label(math.pi/4,-math.pi/4,True),[-1,1,1])
    assert np.allclose(camera_label(0,0,False),[0,0,0])
    xy=t.tensor([[.1,.4],[-.4,.2],[.7,.4]],requires_grad=True)
    vis=t.zeros(3,1,requires_grad=True)
    heat=t.zeros(3,676,requires_grad=True)
    labels=t.tensor([[.3,.4,1],[0.,0.,0],[.7,.1,1]])
    mask=t.tensor([True,True,False])
    a,b=target_losses(xy,vis,heat,grid(26).flatten(1).T,labels,mask)
    g=t.autograd.grad(a+b,(xy,vis,heat))
    assert g[0][1:].abs().sum()==g[2][1:].abs().sum()==0
    assert (g[1][0]<0).all() and (g[1][1]>0).all() and g[1][2]==0
    assert g[0][0,0]<0 and g[2][0].abs().sum()>0
    assert target_losses(xy,vis,heat,grid(26).flatten(1).T,labels,t.zeros_like(mask))[0]==0
    n=12
    y=np.zeros((n,9,4),'f');ok=np.ones((n,2),bool)
    legal=np.ones((n,9,2),bool)
    for k in range(4):
        y[:9,2*k+1,:2]=1
        y[9,2*k+2,:2]=1
    y[10,1,:2]=1; ok[10]=False
    y[11,1,:2]=1; legal[11,2,:]=False
    w,counts=ranking_targets(y,ok,legal)
    assert counts.shape==(4,2,2) and (counts[:,:,0]==9).all() and (counts[:,:,1]==1).all()
    assert np.allclose(w[:9].sum(0),-w[9]) and np.all(w[10:]==0)
    m=t.ones(n,dtype=t.bool)
    pred=t.zeros(n,9,4,requires_grad=True)
    weights=t.from_numpy(w)
    neutral=rank_loss(pred,weights,m)
    assert abs(float(neutral.detach())-math.log(2))<1.e-6
    grad=t.autograd.grad(neutral,pred)[0]
    assert (grad[:9,1::2,:2]<0).all() and (grad[:9,2::2,:2]>0).all()
    assert (grad[9,1::2,:2]>0).all() and (grad[9,2::2,:2]<0).all()
    assert grad[10:].abs().sum()==0 and grad[:,:,2:].abs().sum()==0
    assert rank_loss(pred,t.zeros_like(weights),m)==0
    rank_good=rank_loss(t.from_numpy(4*y-2),weights,m)
    rank_bad=rank_loss(t.from_numpy(2-4*y),weights,m)
    assert rank_good<neutral<rank_bad
    s=np.zeros((4,85));s[:,3]=3;s[:,4]=[20,10,9,1];s[:,5:]=np.tile([2,0,0,3],20)
    ca=np.tile(np.asarray(OFFSETS,dtype='f')[None]*.4,(4,1,1))
    y2,b=generate_labels(s,ca,[])
    assert b.tolist()==[[True,True],[True,False],[False,False],[False,False]]
    s[0,0]=48.6;s[1,3]=4.46;s[2,3]=1.54
    a=legal_holds(s,ca)
    assert a[0,6].tolist()==[True,False] and a[1,3].tolist()==[True,False]
    assert a[2,4].tolist()==[True,False]
    print('LOSS_CHECKS_PASS',dict(groups=16,ordered=float(rank_good),tied=float(neutral.detach()),reversed=float(rank_bad)))
if __name__=='__main__':probe()
