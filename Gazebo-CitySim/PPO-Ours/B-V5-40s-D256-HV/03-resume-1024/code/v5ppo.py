"""PPO camera and dynamics from CitySim B. V5 fixed 40s scenes for training and validation."""
import hashlib,json,math,os,time,zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch
import cityb, tracking_env, quad_tracking_env
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
R=Path(os.environ["runroot"])
S=R/"results"
V=R/"v5/scenes"
B=Path(os.environ["baseB"])
V5_COMMIT="f722f7fc8cbb09fa76d389dc9ac54f6e32cae480"
BASE_COMMIT="9f12897c9738ede58be033af696e4f4968e01383"
H=800
MIN_FRAMES=760
UNIT=2048
META=json.loads((V/"MANIFEST.json").read_text())
assert (META["horizon"],META["hz"],tracking_env.CONTROL_HZ,tracking_env.CAMERA_HZ)==(H,20,20,20)
assert math.isclose(quad_tracking_env.HORIZONTAL_FOV_HALF_RAD,math.radians(45))
assert math.isclose(tracking_env.HORIZONTAL_FOV_HALF_RAD,math.radians(45))
cityb.ROOT=V
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def emit(f,d):
 f=Path(f); tmp=f.with_suffix('.writing')
 tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
 tmp.replace(f)
def read(p):return json.loads(p.read_text())
def scenario(a,b):
 return hashlib.sha256(np.ascontiguousarray(np.r_[a,b.ravel()],dtype='<f8').tobytes()).hexdigest()
def check_bank(split):
 m=META['files'][split]
 assert digest(V/(split+'.npz'))==m['sha256']
 return m
def source(n):return S/f'round-{n:04d}.zip'
def checked(n):
 f=source(n);d=digest(f)
 assert d==(read(f.with_suffix('.json'))["sha256"])
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None
  meta=json.loads(z.read('data'))
  assert meta['num_timesteps']==n*UNIT
 return d
class CityV5PPO(cityb.CityBCore):
 def __init__(self,folder,split):
  assert split in ('train','val','test') and cityb.ROOT==V
  m=check_bank(split)
  super().__init__(cityb.S.parent/"one_pillar.sdf",folder,stage='B',rtf=30,
       tracking_reward='safe-effective-tracking',target_gap_m=2.,camera_resolution=(224,224),split=split)
  assert self.bank['poses'].shape==(m['count'],H+1,4)
  assert self.observation_space.shape==(3,224,224) and self.action_space.shape==(4,)
  assert self.bank['starts'].shape==(m['count'],4)
  cam=ET.parse(folder/'world.sdf').find(".//sensor[@name='front_rgb']/camera")
  assert cam is not None and abs(float(cam.findtext("horizontal_fov"))-math.radians(90))<1e-4
  assert int(cam.findtext('image/width'))==224 and int(cam.findtext('image/height'))==224
  self.bank_sha256=m['sha256']
  self.v5_folder=folder
  emit(folder/'v5-camera.json',dict(split=split,bank_sha256=self.bank_sha256,source=str(V),shape=self.bank['poses'].shape,
   width=224,height=224,hfov_deg=math.degrees(float(cam.findtext('horizontal_fov'))),steps=H,hz=20,seconds=40))
 def tracking_start(self,rng):
  poses=super().tracking_start(rng)
  self.duration=len(self.path)-1
  assert self.duration==H
  return poses
 def reset(self,*,seed=None,options=None):
  obs,info=super().reset(seed=seed,options=options)
  assert self.duration==H and self.elapsed==0 and obs.shape==(3,224,224)
  assert np.array_equal(self.bank['poses'][self.active_id],self.path)
  self.route_key=int(self.bank['seeds'][self.active_id])
  self.route_label='/'.join(self.bank['modes'][self.active_id].tolist())
  return obs,info
 def measure(self,pursuer,target,collided):
  # Pass the C1 camera-row score to the existing tracking reward in stage B.
  info=super().measure(pursuer,target,collided)
  info.update(self.vertical_center_measurement(pursuer,target))
  return info
 def step(self,action):
  obs,r,terminated,truncated,info=super().step(action)
  assert self.duration==H and self.elapsed<=H
  assert not truncated or self.elapsed==H
  info.update(episode_duration_steps=H,route_seed=self.route_key,route_mode=self.route_label,route_id=int(self.active_id))
  return obs,r,terminated,truncated,info
def train_factory(dest,index):
 time.sleep(.85*index)
 f=dest/f'sim-{index}'
 env=CityV5PPO(f,'train')
 return Monitor(env,str(f/'episodes'),info_keywords=('episode_duration_steps','route_id','route_seed','route_mode','collision'))
def preflight():
 torch.set_num_threads(1)
 data={}; uniq=set(); seeds=set()
 for s,N in [('train',4096),('val',128),('test',100)]:
  m=check_bank(s)
  with np.load(V/(s+'.npz'),allow_pickle=False) as d:
   a,b=d['starts'],d['poses']
   assert b.shape==(N,801,4) and a.shape==(N,4)
   assert np.isfinite(a).all() and np.isfinite(b).all()
   modes=set(map(tuple,d['modes'].tolist()))
   assert len(modes)==(32 if s=='test' else 48)
   for seed,trajectory in zip(d['seeds'],b):
    key=hashlib.sha256(trajectory.tobytes()).hexdigest()
    assert key not in uniq and int(seed) not in seeds
    uniq.add(key);seeds.add(int(seed))
   data[s]=dict(shape=list(b.shape),modes=len(modes),sha256=m['sha256'])
   print(s,data[s],flush=True)
 assert len(uniq)==4324
 emit(S/'banks.json',dict(v5=V5_COMMIT,base=BASE_COMMIT,parent_sha256=None,banks=data,hz=20,horizon=H,seconds=40))
 print("PREFLIGHT_OK",flush=True)
if __name__=='__main__':preflight()
