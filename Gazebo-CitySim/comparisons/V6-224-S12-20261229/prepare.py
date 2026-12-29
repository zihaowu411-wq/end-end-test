from pathlib import Path
import os,hashlib
p=Path('v6/v6.py')
s=p.read_text()
for a,b in [('(256,144)','(224,224)'),('(3,144,256)','(3,224,224)'),('math.radians(70)','math.radians(90)')]:
 assert a in s
 s=s.replace(a,b)
s=s[:s.index('    def step(self,action):')]+'''    # Inference only. Let the original B transition supply Gazebo frames.
    def step(self,action):
        return cityb.CityBCore.step(self,action)
'''
s=s[:s.index('        self.transverse_shaping=')]+s[s.index('        self.route_key='):]
s=s.replace('self.transverse_clearance_shaping=True','self.transverse_clearance_shaping=False').replace('self.reward_id=REWARD_ID','self.reward_id="evaluation-only"')
Path('v6/frozen224.py').write_text(s)
from frozen224 import *
from dvat.policy import load_actor
from sb3_contrib import RecurrentPPO
import torch,torchvision,stable_baselines3
print(torch.__version__,torchvision.__version__,stable_baselines3.__version__)
print(tracking_env.HORIZONTAL_FOV_HALF_RAD, len(cityb.geo))
assert digest('models/ppo.zip')=='faca857efd33690168ace194c48c0ce795a3f0651615ae1fcaa3f532b15db834'
for split in ('val','train'):
 with np.load(BANK/(split+'.npz')) as d:
  print(split, d.files, np.unique(d['site'],return_counts=True),np.unique(d['mode'],return_counts=True))
  print(d['params'][::8][:6],d['window'][:3])
model=RecurrentPPO.load('models/ppo.zip',device='cuda')
print(model.policy)

