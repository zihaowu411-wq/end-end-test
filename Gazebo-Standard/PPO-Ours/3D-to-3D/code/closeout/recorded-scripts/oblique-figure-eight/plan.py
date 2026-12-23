import csv,json,math,sys
from pathlib import Path
import numpy as np
from c2_layout import sample_layout
from quad_tracking_env import TARGET_CUBE_SIDE_M

out,old,trace=map(Path,sys.argv[1:])
rows=[r for r in csv.DictReader(trace.open()) if int(r['seed'])==28400]
assert len(rows)==3000 and rows[0]['route_mode']=='figure-eight'
xy=np.asarray([[float(r[k]) for k in ('x','y','target_x','target_y')] for r in rows]).reshape(-1,2,2)
z=np.asarray([[float(r[k]) for k in ('z','target_z')] for r in rows])
midpoints=xy.mean(axis=1)
m=np.concatenate((midpoints[:1]-(midpoints[1:2]-midpoints[:1]),midpoints))
h=np.hanning(33);h/=h.sum()
smooth=np.stack([np.convolve(np.pad(m[:,i],(16,16),mode='edge'),h,mode='valid') for i in range(2)],axis=1)
rng=np.random.default_rng(28400);rng.uniform(.60,.95,4);rng.choice([-1,1]);rng.uniform(.11,.20)
layout=sample_layout(rng,.05,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',require_interior_encounters=True)
assert layout.kind=='figure-eight' and np.allclose(xy[:,1],layout.xy[1:],atol=1e-7)

cam_z=2.65+7.5*math.tan(math.radians(28))
def score(angle):
    v=np.array([math.cos(angle),math.sin(angle)])
    positions=smooth[1:]+7.5*v
    visible=np.ones(xy.shape[:2],dtype=bool)
    for p in layout.pillars:
        c,s=math.cos(p.yaw),math.sin(p.yaw)
        rot=np.array([[c,-s],[s,c]])
        center=(p.x,p.y)
        lo_start=(positions-center)@rot
        lo_end=(xy-center)@rot
        d=lo_end-lo_start[:,None,:]
        d=np.where(abs(d)<1e-9,1e-9,d)
        h=np.asarray(p.half_size)+.08
        t1=(-h-lo_start[:,None,:])/d
        t2=(h-lo_start[:,None,:])/d
        enter=np.minimum(t1,t2).max(axis=2)
        leave=np.maximum(t1,t2).min(axis=2)
        crosses=(enter<=leave)&(enter<1)&(leave>0)
        altitude_at_exit=cam_z+(z-cam_z)*np.clip(leave,0.,1.)
        visible &= ~(crosses&(altitude_at_exit<=6.0))
    lateral=abs((xy[:,1]-xy[:,0])@np.array([-v[1],v[0]]))
    return float(visible.all(axis=1).mean()-.06*(lateral<.45).mean())
angles=[(d,score(math.radians(d))) for d in range(0,360,5)]
best,value=max(angles,key=lambda x:x[1])
v=np.array([math.cos(math.radians(best)),math.sin(math.radians(best))])
(out/'camera-points.json').write_text(json.dumps((smooth+7.5*v).tolist())+'\n')
code=(old/'side_camera.py').read_text()
assert code.count('math.radians(135)')==1
(out/'side_camera.py').write_text(code.replace('math.radians(135)',f'math.radians({best})'))
(out/'replay.py').write_text((old/'replay.py').read_text())
print('Oblique azimuth',best,'visibility score',round(value,3),'frames',len(rows))

