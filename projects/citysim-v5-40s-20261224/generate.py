"""Generate the CitySim V5 training and validation banks offline. Preserve test.npz."""
import numpy as np,os,json,hashlib,math
from pathlib import Path as P
from collections import Counter
root=P(__file__).resolve().parent
out=root/'scenes'
v4=P(os.environ['V4'])
world=np.load(root/'tools/city.npz',allow_pickle=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# 5 cm conservative raster for rejection only. Acceptance is independently rechecked.
step=.05
free=np.ones((2001,2001),bool)
for key,buffer in [('collision',1.35),('visual',.93)]:
 for lo,hi in world[key]:
  if hi[2]<.6 or lo[2]>5.5:continue
  r=buffer+.04
  i=np.maximum(0, np.floor((lo[:2]-r+50)/step).astype(int))
  j=np.minimum(2001, np.ceil((hi[:2]+r+50)/step).astype(int)+1)
  u=np.arange(i[0],j[0])*step-50;v=np.arange(i[1],j[1])*step-50
  dx=np.maximum(0,np.maximum(lo[0]-u,u-hi[0]));dy=np.maximum(0,np.maximum(lo[1]-v,v-hi[1]))
  free[i[0]:j[0],i[1]:j[1]] &= dx[:,None]**2+dy[None,:]**2>=r*r
def clear(xy):
 if abs(xy).max()>48.90:return False
 i,j=np.rint(xy.T*20+1000).astype(int)
 return bool(free[i,j].all())
def smooth(x):
 u=np.clip(x,0.,1.)
 return u*u*(3-2*u)
t=np.arange(801)/20
modes=[(h,s,z) for h in ('straight','small_turn','large_turn','smooth_curve','multi_turn','s_curve') for s in ('constant','variable') for z in ('level','rise','descend','sinusoid')]
anchors=np.array([(i*23.5,j*23.5) for i in (-1,0,1) for j in (-1,0,1)])
def make(h,s,z,site,r):
 speed=np.full(800,r.uniform(.6,.95)) if s=='constant' else np.repeat(r.uniform(.6,.95,14),60)[:800]
 v=r.uniform
 sg=1 if r.random()<.5 else -1
 yaw0=r.integers(4)*math.pi/2
 m=400
 if h=='straight':
  a=np.full(801,yaw0+v(-.074,.074))
 elif h=='small_turn':
  T=v(3,9);tt=v(0,40-T);i=np.deg2rad(v(20,40))*sg
  a=yaw0+v(-.09,.09)+i*(smooth((t-tt)/T)-(tt<20))
  m=round(20*(tt+T/2))
 elif h=='large_turn':
  T=v(3.2,7.8);tt=v(2,38-T);i=np.deg2rad(v(73,100))*sg
  a=yaw0+v(-.052,.052)+i*smooth((t-tt)/T);m=round(20*(tt+T/2))
 elif h=='smooth_curve':
  T=v(4,11);tt=v(1,39-T);u=np.clip((t-tt)/T,0.,1.)
  a=yaw0+v(-.045,.045)+sg*np.deg2rad(v(20,70))*.5*(1-np.cos(2*np.pi*u)); m=round(20*(tt+T/2))
 elif h=='multi_turn':
  # A street corner plus a heading change on each side. Some routes have a pair of full corners.
  if r.random()<.40 and speed.mean()>.77:
   length=speed.cumsum()*.05
   tt=v(1.8,4.3);T=v(3.6,5.6);U=v(3.4,5.1)
   end=length[min(799,round(tt*20))]+23.5+v(-.15,.6)
   tt2=np.searchsorted(length,end)/20
   if tt2>38:return None
   a=yaw0+v(-.04,.04)+sg*(np.deg2rad(v(88,92))*smooth((t-tt)/T+.5)+r.choice([-1,1])*np.deg2rad(v(84,96))*smooth((t-tt2)/U+.5));m=int(tt*20)
  else:
   T=v(4,6.4);tt=v(13,21)
   i=sg*np.deg2rad(v(83,97));l=r.choice([-1,1])*np.deg2rad(v(16,34));b=r.choice([-1,1])*np.deg2rad(v(16,34))
   a=yaw0+v(-.05,.05)+l*(smooth((t-v(1,4))/v(3,6))-1)+i*smooth((t-tt)/T)+b*smooth((t-v(29,34))/v(3,5))
   m=round((tt+T/2)*20)
 else:
  periods=r.integers(2,5)
  angle=2*np.pi*periods*t/40+v(-np.pi,np.pi)
  a=yaw0+v(-.025,.025)+sg*np.deg2rad(v(14,34))*np.cos(angle)
 mid=(a[:-1]+a[1:])/2
 ds=speed*.05*np.sinc(np.diff(a)/(2*np.pi))
 xy=np.zeros((801,2));xy[1:]=np.cumsum(ds[:,None]*np.array([np.cos(mid),np.sin(mid)]).T,axis=0)
 xy+=site+v(-1.4,1.4,2)-xy[m]
 if not clear(xy[::10]) or not clear(xy):return None
 ref=xy-2*np.stack([np.cos(a),np.sin(a)],1)
 if not clear(ref):return None
 amp=v(.9,1.1)
 alt={'level':np.full(801,3.),'rise':3+amp*t/40,'descend':3-amp*t/40,'sinusoid':3+r.choice([-1,1])*amp*np.sin(2*np.pi*t/v(10,14))}[z]
 pose=np.column_stack([xy,a,alt])
 start=np.r_[ref[0],a[0]+v(-.1,.1),3.]
 return pose,start
def main():
 assert sha(out/'test.npz')==sha(v4/'test.npz')
 for j,(split,n) in enumerate([('train',4096),('val',128)]):
  p=out/(split+'.npz')
  if p.exists():raise FileExistsError(p)
  data=[];r0=np.random.default_rng(782401+j)
  order=np.concatenate([r0.permutation(len(modes)) for k in range(1+n//len(modes))])[:n]
  centers=r0.permutation(np.arange(n)%9)
  for index in range(n):
   seed=4100000+j*10000+index
   r=np.random.default_rng(seed);mode=modes[order[index]];anch=anchors[centers[index]]
   for k in range(5000):
    got=make(*mode,anch,r)
    if got is not None:break
   else:raise RuntimeError((split,index,mode,anch))
   data.append((*got,seed,mode,anch,k+1))
   if (index+1)%256==0:print(split,index+1,flush=True)
  poses,starts,seeds,labels,sites,attempts=map(np.asarray,zip(*data))
  np.savez_compressed(out/(split+'.candidate.npz'),poses=poses,starts=starts,seeds=seeds,modes=labels,sector_centers=sites,attempts=attempts)
  print(split,'complete',np.max(attempts),np.mean(attempts),flush=True)
if __name__=='__main__':main()
