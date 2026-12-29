import os,sys,time,math,hashlib,json,traceback
from pathlib import Path as P
from frozen224 import *
from dvat.environment import OfficialTracking
from dvat.physics import rotation
from dvat.policy import load_actor,infer
from sb3_contrib import RecurrentPPO
from metrics_lib import paper_scores
import torch
torch.set_num_threads(1)
def ids(split='val',N=100):
 with np.load(BANK/(split+'.npz')) as f:
  idx=f['params'][:,4]==90
  rng=np.random.default_rng(36562)
  a,b=(rng.permutation(np.flatnonzero(idx==v))[:N//2] for v in [0,1])
  return np.array([a,b]).T.ravel().tolist()
def toxyz(p):
 return np.array([p.x,p.y,p.z])
def pose(p):
 return [p.x,p.y,p.z,p.yaw]
class PP(CityV6):
 def __init__(self,folder,split='val',variant='C'):
  self.variant=variant
  self.posts=SITES
  super().__init__(folder,split)
  cam=ET.parse(P(folder)/"world.sdf").find(".//sensor[@name='front_rgb']/camera")
  assert all(int(cam.findtext("image/"+s))==224 for s in ('width','height'))
 def build_world(self,template,output,rtf):
  super().build_world(template,output,rtf)
  if self.variant=='C':return
  tree=ET.parse(output)
  link=tree.find(".//model[@name='city_block']/link[@name='streets']")
  if self.variant in ('A','B'):
   self.posts=[] if self.variant=='A' else [(x+2.4,y+2.4) for x,y in SITES]
   for i in range(len(SITES)):
    for tag in ('visual','collision'):
     item=link.find(f"{tag}[@name='v6_lamp_{i}_{tag}']")
     if not self.posts:link.remove(item)
     else:
      u=item.find('pose')
      u.text=' '.join(map(str,self.posts[i]))+' '+' '.join(u.text.split()[2:])
  else: raise ValueError(self.variant)
  tree.write(output,encoding='utf-8',xml_declaration=True)
 def target_occluded(self,cx,cy,target):
  return cityb.CityBCore.target_occluded(self,cx,cy,target) or any(blocked_by_post(cx,cy,target.x,target.y,x,y) for x,y in self.posts)
class DV(OfficialTracking,PP):pass
def loadmodel(m,e=None):
 if m=='ppo':
  model=RecurrentPPO.load('models/ppo.zip',device='cuda').policy
  model.set_training_mode(False)
 else:
  sha={'dv6':'522141246b23a35125a27979253692c479d85ec7b543000bf5f881d05edc5260','dv7':'a5aad916e9fb4464c465ea91bdf01e1404499aaf3d2c53d1b9d1aec7091c8c35'}[m]
  assert digest('models/'+m+'.pt')==sha
  model=load_actor(P('models/'+m+'.pt'),e,'cuda')
 return model.requires_grad_(False).eval()

