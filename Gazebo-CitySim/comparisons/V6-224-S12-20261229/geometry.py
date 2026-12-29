import numpy as np
from pathlib import Path as P
import json,math
from frozen224 import SITES,focus_box,BANK,cityb
from design import route,actions
from common import ids
rotors=np.array([[.13,-.22],[-.13,.2],[.13,.22],[-.13,-.2]])
corners=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
def gaps(p,cen,half):
 x,y,z,a=p.T;c=np.cos(a);s=np.sin(a);x=x-cen[0];y=y-cen[1]
 u,v=half
 def metric(x,y,h,k):return np.hypot(np.maximum(abs(x)-h,0),np.maximum(abs(y)-k,0))
 d=np.full(len(p),1e5)
 for i,j in corners:
  d=np.minimum(d,metric(x+.235*(c*i-s*j),y+.235*(s*i+c*j),u,v))
  d=np.minimum(d,metric(c*(x-i*u)+s*(y-j*v),-s*(x-i*u)+c*(y-j*v),.235,.235))
 hit=(abs(x)<=u+.235*(abs(c)+abs(s)))&(abs(y)<=v+.235*(abs(c)+abs(s)))&(abs(c*x+s*y)<=.235+u*abs(c)+v*abs(s))&(abs(-s*x+c*y)<=.235+u*abs(s)+v*abs(c))
 d[hit]=0
 for i,j in rotors:d=np.minimum(d,metric(x+c*i-s*j,y+s*i+c*j,u,v)-.10)
 return np.maximum(d,0)
def boxes():
 boxes=[]
 for x,y,z,c,s,u,v,h,n in cityb.geo:
  assert abs(c*s)<1e-6
  boxes.append([x,y,z,abs(c)*u+abs(s)*v,abs(s)*u+abs(c)*v,h])
 return np.array(boxes+[[x,y,3.62,.17,.17,3.62] for x,y in SITES])
BOX=boxes()
def local(p,rad):
 hi=p[:,:3].max(0)+rad;lo=p[:,:3].min(0)-rad
 return BOX[np.all((BOX[:,:3]+BOX[:,3:]>=lo)&(BOX[:,:3]-BOX[:,3:]<=hi),axis=1)]
def check(p,t):
 x,y,z,a=p.T;c=np.cos(a);s=np.sin(a)
 d=t[:,:3]-p[:,:3];g=np.linalg.norm(d,axis=1)
 f=d[:,0]*c+d[:,1]*s-.27;side=-d[:,0]*s+d[:,1]*c
 vis=f>=np.maximum(abs(side),abs(d[:,2]))
 orig=p[:,:3]+np.stack([.27*c,.27*s,np.zeros_like(c)],axis=1)
 v=t[:,:3]-orig; v[abs(v)<1e-12]=1e-12
 gap=1e4;tg=1e4
 for b in local(np.vstack([p,t]),.5):
  h,k=b[:3],b[3:]
  w=(h-orig)/v;dv=k/abs(v)
  occ=np.maximum(np.max(w-dv,1),0)<np.minimum(np.min(w+dv,1),1)
  vis&=~occ
  for a1,ix in [(p,0),(t,1)]:
   close=(abs(a1[:,0]-h[0])<k[0]+2.)&(abs(a1[:,1]-h[1])<k[1]+2.)&(abs(a1[:,2]-h[2])<k[2]+.055)
   if close.any():
    m=gaps(a1[close],h,k[:2]).min()
    if ix:tg=min(tg,m)
    else:gap=min(gap,m)
 return float(gap),float(tg),int(vis[1:].sum()),int(((g[1:]>=1.5)&(g[1:]<=2.5)&vis[1:]).sum())
def routes():
 data=dict(np.load(BANK/'val.npz'));out=[]
 for i in ids():
  pars=data['params'][i].copy();args=[int(pars[0]),*pars[1:]]
  t,p,w=route(*args)
  assert np.allclose(t,data['poses'][i]) and np.allclose(p[0],data['starts'][i])
  ops=actions(p)
  name,cen,half,corner=focus_box(int(pars[0]),pars)
  assert name==data['object_name'][i]
  a,b,v,q=check(p[:,[0,1,3,2]],t[:,[0,1,3,2]])
  m=p[:,[0,1,3,2]]
  gd=gaps(m,cen,half)
  out.append(dict(i=i,ref_min=a,target_min=b,visible=v,valid=q,action=float(abs(ops).max()),t_min=int(gd.argmin()),t_clear=int(np.max(np.where(gd<=gd.min()+.8)[0])),zmin=float(p[:,3].min()),zmax=float(p[:,3].max()),name=name))
 print('n',len(out),'worst',[(k,min(x[k] for x in out),max(x[k] for x in out)) for k in ['ref_min','target_min','visible','valid','action','t_min','t_clear','zmin','zmax']])
 print('infeasible',[(r['i'],r['ref_min'],r['target_min'],r['valid']) for r in out if min(r['ref_min'],r['target_min'])<=0 or r['valid']<760 or r['action']>1.0001][:8])
 P('results/reference.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':routes()

