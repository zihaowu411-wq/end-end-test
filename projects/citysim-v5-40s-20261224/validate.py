"""Verify all routes separately from proposal generation, including the frozen test bank."""
from pathlib import Path as P
import hashlib,json,os,numpy as np,ctypes as c,csv
from collections import Counter
root=P(__file__).resolve().parent
v4=P(os.environ['V4'])
path=root/'scenes';tools=root/'tools'
world=np.load(tools/'city.npz')
geo=json.loads((tools/'geometry.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert max(geo['radii'].values())<=.4
assert sha(path/'test.npz')==sha(v4/'test.npz')==json.loads((v4/'MANIFEST.json').read_text())['files']['test']['sha256']
nearest=c.CDLL(str(tools/'nearest.so')).nearest
nearest.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_int,c.c_void_p];nearest.restype=None
def check(pts,ob):
 x=np.ascontiguousarray(pts,dtype=np.float64);b=np.ascontiguousarray(ob,dtype=np.float64)
 n,t,_=x.shape; assert x.shape[-1]==3 and b.shape[1:]==(2,3)
 r=np.empty((n,3));nearest(x.ctypes.data,n,t,b.ctypes.data,len(b),r.ctypes.data)
 return r
def report():
 stats={};unique=set();seedset=set();table=[]
 for split,count in [('train',4096),('val',128),('test',100)]:
  dest=path/(split+'.npz')
  f=dest if dest.exists() else path/(split+'.candidate.npz')
  bank=np.load(f,allow_pickle=False)
  a=bank['poses'];assert a.shape==(count,801,4) and np.isfinite(a).all()
  p=a[:,:,[0,1,3]]
  assert np.allclose(p[:,0,2],3) and np.allclose(np.linalg.norm(bank['starts'][:,:2]-p[:,0,:2],axis=-1),2.)
  v=np.linalg.norm(np.diff(p[:,:,:2],axis=1),axis=-1)*20
  assert v.min()>.599 and v.max()<.950001
  assert np.abs(np.diff(p[:,:,2],axis=1)).max()<=.05*.692
  assert np.linalg.norm(np.diff(p,axis=1),axis=-1).max()<=.060
  assert abs(p[:,:,:2]).max()+.43<49.5 and p[:,:,2].min()-.43>1.3 and p[:,:,2].max()+.43<4.7
  ref=np.stack([a[:,:,0]-2*np.cos(a[:,:,2]),a[:,:,1]-2*np.sin(a[:,:,2]),a[:,:,3]],axis=2)
  assert np.allclose(ref[:,0],bank['starts'][:,[0,1,3]])
  assert abs(ref[:,:,:2]).max()<=49.5
  col=check(p,world['collision']);vis=check(p,world['visual'])
  cmin=col[:,0]-.43;vmin=vis[:,0]-.43
  # Time-wise conservative lower bound, includes the footprint, spin and interpolation allowance.
  assert cmin.min()>0 and vmin.min()>0
  if split!='test':assert cmin.min()>=.90 and vmin.min()>=.50
  clim=world['collision'];tower=clim[clim[:,1,2]>=1.1]
  xy=tower.copy();xy[:,0,2]=-99;xy[:,1,2]=99
  ground=np.minimum(check(p,xy)[:,0],check(ref,xy)[:,0])
  assert ground.min()>=1.35-1e-5
  nr=Counter('/'.join(s) for s in bank['modes']);sites=Counter(str(tuple(s.tolist())) for s in bank['sector_centers'])
  assert len(nr)==(32 if split=='test' else 48) and len(sites)==9
  assert max(nr.values())-min(nr.values())<=1
  if f!=dest:
   np.savez_compressed(dest,**{k:bank[k] for k in bank.files},clearance=ground,collision_lower=cmin,visual_lower=vmin)
  for i,s in enumerate(bank['seeds']):
   key=hashlib.sha256(a[i].tobytes()).hexdigest()
   assert int(s) not in seedset and key not in unique
   unique.add(key);seedset.add(int(s))
   table.append(dict(split=split,idx=i,seed=int(s),mode='/'.join(bank['modes'][i]),collision_lower=cmin[i],visual_lower=vmin[i],object=world['visual_names'][int(vis[i,2])],nearest_step=int(vis[i,1]),length_xy=v[i].sum()/20))
  stats[split]=dict(count=count,shape=list(a.shape),mode_counts=nr,anchors=sites,min_physical_m=cmin.min(),min_visual_m=vmin.min(),min_ground_m=ground.min(),visual_lower_under_05=int(sum(vmin<.50)),range_xy_m=[v.sum(1).min()/20,v.sum(1).max()/20],sha256=sha(dest))
  print(split,count,len(nr),len(sites),cmin.min(),vmin.min(),ground.min(),'under .5',sum(vmin<.5),flush=True)
 with (root/'checks/clearance.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 assert len(unique)==len(seedset)==4324
 (path/'MANIFEST.json').write_text(json.dumps(dict(files=stats,unique=len(unique),horizon=800,hz=20,body_radius_m=.40,between_samples_m=.03,source=geo,frozen_test='V4 test, unchanged',use='New train and validation meet 0.5 m visual envelope clearance. Test remains on the frozen V4 protocol. Static map and scripted target only.'),indent=2))
if __name__=='__main__':report()
