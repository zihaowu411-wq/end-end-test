import os,sys,math,time,json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
from math import sin,cos,atan2,pi,hypot
import numpy as np
from PIL import Image
from tracking_env import Pose
from quad_tracking_env import FreeFlightQuadTracking
ROOT=Path(os.environ['work'])
S=Path(os.environ['src'])
MAP=ROOT/'F5.sdf'
assert hashlib.sha256(MAP.read_bytes()).hexdigest()=='df94f76911772785e084e340a4239631febcbb23ef38e4475a1d7611b689537b'
scene=ET.parse(MAP).find('world')
geo=[]
for k in scene.findall(".//model[@name='F5_01_structure']/link/collision"):
 x,y,z,_,_,a=map(float,k.findtext('pose').split())
 dx,dy,dz=map(float,k.findtext('geometry/box/size').split())
 geo.append((x,y,z,cos(a),sin(a),dx/2,dy/2,dz/2,k.get('name')))
assert len(geo)==281
# OBB slabs for visibility, XY SAT plus height for conservative body envelope diagnostic
def near(x,y,rad):
 return [v for v in geo if abs(x-v[0])<v[5]+v[6]+rad and abs(y-v[1])<v[5]+v[6]+rad]
def blocked(p,t):
 x0=p.x+.27*cos(p.yaw); y0=p.y+.27*sin(p.yaw)
 dx=t.x-x0;dy=t.y-y0;dz=t.z-p.z
 for x,y,z,c,s,u,v,h,n in near(x0,y0,hypot(dx,dy)+.01):
  a=x0-x;b=y0-y;lo,hi=0.,1.
  for q,d,m in ((c*a+s*b,c*dx+s*dy,u),(-s*a+c*b,-s*dx+c*dy,v),(p.z-z,dz,h)):
   if abs(d)<1e-10:
    if abs(q)>m:break
   else:
    e,f=(-m-q)/d,(m-q)/d
    lo=max(lo,min(e,f));hi=min(hi,max(e,f))
    if lo>hi:break
  else:return n
 return ''
def envelope(p):
 for x,y,z,c,s,u,v,h,n in near(p.x,p.y,.5):
  if abs(p.z-z)>h+.12:continue
  dx=p.x-x;dy=p.y-y
  a=c*dx+s*dy;b=-s*dx+c*dy;C=cos(p.yaw);D=sin(p.yaw)
  co=abs(c*C+s*D);si=abs(c*D-s*C)
  if (abs(a)<=u+.25*co+.32*si and abs(b)<=v+.25*si+.32*co and
    abs(C*dx+D*dy)<=.25+u*co+v*si and abs(C*dy-D*dx)<=.32+u*si+v*co):return n
 return ''
class City(FreeFlightQuadTracking):
 def build_world(self,template,output,rtf):
  super().build_world(template,output,rtf)
  tree=ET.parse(output);w=tree.find('world')
  for obj in list(w):
   if obj.tag in ['light','scene'] or obj.get('name')=='floor':w.remove(obj)
  for obj in scene:
   if obj.tag in ['light','scene','model']:w.append(obj)
  tree.write(output,encoding='utf-8',xml_declaration=True)
 def start(self,p,t):
  self.pursuer_vertical_speed=0.
  self._teleport(p,t);self.advance(100)
  self._teleport(p,t);x,y,hit=self.advance(100)
  if math.dist((x.x,x.y,x.z),(p.x,p.y,p.z))>.02 or math.dist((y.x,y.y,y.z),(t.x,t.y,t.z))>.02 or hit:raise RuntimeError('bad reset '+str((p,x,t,y,hit)))
  return x,y
def make(out):
 return City(S.parent/'one_pillar.sdf',out,stage='B',rtf=30,tracking_reward='safe-effective-tracking',target_gap_m=2.,camera_resolution=(256,144))
if __name__=='__main__':
 import torch
 from sb3_contrib import RecurrentPPO
 torch.set_num_threads(1)
 e=make('probe')
 try:
  p=Pose(-1,-11,pi/2,3);t=Pose(-1,-9,pi/2,3)
  x,y=e.start(p,t)
  print('direct',x,y,blocked(p,t),e.image_stamp,e.sim_stamp)
  fr=e.front_frame.copy();Image.fromarray(fr).save('probe/front.png')
  print('red pixels',int(((fr[:,:,0]>95)&(fr[:,:,1]<70)&(fr[:,:,2]<70)).sum()))
  for k in ['B','C1','C2']:
   m=RecurrentPPO.load(os.environ[k],device='cpu')
   print(k,m.predict(e.observation(),deterministic=True)[0])
   assert m.observation_space==e.observation_space and m.action_space==e.action_space
  t0=time.monotonic()
  for i in range(100):
   e._teleport(p,t);e.advance()
  print('100 steps',time.monotonic()-t0)
  a=Pose(-1,-11,pi,3);b=Pose(-22,-11,pi,3)
  e.start(a,b);print('blocked',blocked(a,b));Image.fromarray(e.front_frame).save('probe/blocked.png')
  v=Pose(-2.95,-12.25,pi/2,3);e._teleport(v,t);print('contact',envelope(v),e.advance())
 finally:e.close()

