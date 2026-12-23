import sys,csv,math,json
from pathlib import Path
import numpy as np
from c2_layout import sample_layout
from quad_tracking_env import TARGET_CUBE_SIDE_M
dst=Path(sys.argv[1])
rows=list(csv.DictReader(Path(sys.argv[2]).open()))
xy=np.asarray([[float(r[k]) for k in ('x','y','target_x','target_y')] for r in rows]).reshape(-1,2,2)
initial=np.array([[[xy[0,0,0],xy[0,0,1]-.05],[xy[0,1,0],xy[0,1,1]-.05]]])
xy=np.concatenate((initial,xy),axis=0)
reference=xy.mean(axis=1)
rng=np.random.default_rng(28451);rng.uniform(.60,.95,4);rng.choice([-1,1]);rng.uniform(.11,.20)
layout=sample_layout(rng,.05,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',require_interior_encounters=True)
assert np.allclose(xy[1:,1,:],layout.xy[1:],atol=1e-7)
def visibility(camera):
    visible=np.ones(xy.shape[:2],dtype=bool)
    for p in layout.pillars:
        c,s=math.cos(p.yaw),math.sin(p.yaw)
        rot=np.array([[c,-s],[s,c]])
        rect=np.asarray(p.half_size)+.10
        local=(camera-(p.x,p.y))@rot
        obj=(xy-(p.x,p.y))@rot
        delta=obj-local[:,None,:]
        safe=np.where(abs(delta)<1e-9,1e-9,delta)
        bounds1=(-rect-local[:,None,:])/safe
        bounds2=(rect-local[:,None,:])/safe
        lo=np.minimum(bounds1,bounds2).max(axis=2)
        hi=np.maximum(bounds1,bounds2).min(axis=2)
        visible &= ~((lo<=hi)&(lo<1)&(hi>0))
    return visible
angles=np.deg2rad(np.r_[np.arange(-55,56,5),np.arange(125,236,5)])
samples=[]
for angle in angles:
    camera=reference+8.2*np.array([math.cos(angle),math.sin(angle)])
    s=visibility(camera)
    samples.append((float(s.all(axis=1).mean()),float(np.rad2deg(angle)),float(s.mean())))
print('best constant direction',sorted(samples,reverse=True)[:6])
# Choose a continuous mostly horizontal side camera by gently changing its azimuth
# as nearby obstacles cross the line of sight.
costs=[]
for angle in angles:
    camera=reference+8.2*np.array([math.cos(angle),math.sin(angle)])
    s=visibility(camera)
    costs.append((2-s.sum(axis=1))*1.0+.27*abs(math.sin(angle)))
costs=np.asarray(costs).T
n,k=costs.shape
transport=np.zeros((k,k))+10000.
for i in range(k):
    for j in range(k):
        d=abs(i-j)
        if i//23==j//23 and d<=1:
            transport[i,j]=0 if d==0 else 2.45
acc=costs[0].copy()
parents=np.zeros((n,k),dtype=int)
for t in range(1,n):
    candidates=acc[:,None]+transport
    parents[t]=np.argmin(candidates,axis=0)
    acc=candidates[parents[t],np.arange(k)]+costs[t]
best=int(np.argmin(acc));indices=np.empty(n,dtype=int);indices[-1]=best
for t in range(n-1,0,-1):
    indices[t-1]=parents[t,indices[t]]
path=angles[indices]
kernel=np.hanning(61);kernel/=kernel.sum()
path=np.convolve(np.pad(path,(30,30),mode='edge'),kernel,mode='valid')
camera=reference+8.2*np.stack([np.cos(path),np.sin(path)],axis=1)
actual=visibility(camera)
yaw=path+math.pi
poses=[[float(x),float(y),2.7,float(a)] for (x,y),a in zip(camera,yaw)]
print('dynamic side both visible',actual.all(axis=1).mean(),'per aircraft',actual.mean(axis=0),'heading limits',np.rad2deg(path).min(),np.rad2deg(path).max())
(dst/'side-camera-path.json').write_text(json.dumps(poses)+'\n')
