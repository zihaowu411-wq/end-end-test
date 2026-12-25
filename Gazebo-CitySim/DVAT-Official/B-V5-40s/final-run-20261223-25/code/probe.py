import os,sys,json,time,math,hashlib,numpy as np, copy
from pathlib import Path as P
from xml.etree import ElementTree as ET
import evaluate_v5 as ev
from parity_city import CityVisualParity,S,ROOT
from dvat.physics import Flight
split=sys.argv[1]
ids=list(map(int,sys.argv[2:]))
z=ROOT/'checks'
class Probe(CityVisualParity):
 def build_world(self,template,output,rtf):
  super().build_world(template,output,rtf)
  tree=ET.parse(output);p=tree.find(".//model[@name='pursuer']");t=tree.find(".//model[@name='target']")
  data=np.load(ROOT/'scenes'/(split+'.npz'))
  for m,b in [(p,data['starts'][ids[0]]),(t,data['poses'][ids[0],0])]:
   m.find('pose').text=' '.join(map(str,[b[0],b[1],b[3],0,0,b[2]]))
  for l in p.findall('link'):
   q=t.find("link[@name='%s']"%l.get('name'))
   v=l.find("sensor[@type='contact']")
   assert v.findtext('contact/collision')==q.find('collision').get('name')
   l.remove(v);q.append(v)
  assert len(t.findall(".//sensor[@type='contact']"))==5
  tree.write(output,encoding='utf-8',xml_declaration=True)
 def reset(self,*args,**kwargs):
  res=super().reset(*args,**kwargs);self.begin=self.sim_stamp
  def follow(u):
   x,y,a,h=self.path[self.elapsed+1]
   f=Flight.stationary([x-2*math.cos(a),y-2*math.sin(a),h],a)
   self.flight.position=f.position;self.flight.attitude=f.attitude
  self.flight.advance=follow
  return res
probe=Probe(S.parent/'one_pillar.sdf',z/f'probe-{split}',stage="B",rtf=30,tracking_reward="safe-effective-tracking",target_gap_m=2.,camera_resolution=(224,224),split=split)
# Validation of scene and 800-step termination only. Use a scripted reference in this process.
ev.infer=lambda policy,frames:np.array([0.,0.,0.,-.12])
try:
 for i in ids:
  trace=[]
  result=ev.trial(probe,None,'dvat',i,trace)
  time.sleep(.15)
  hits=[str(c) for c in probe.labels if c[0]>probe.begin]
  d=dict(split=split,route=i,mode=str(probe.bank["modes"][i]),steps=len(trace),seconds=(probe.sim_stamp-probe.begin)*1e-9,target_pose_error_max=result["target_max_drift_m"],contacts=hits)
  print(json.dumps(d),flush=True)
  assert d['seconds']==40 and len(trace)==800 and not hits and not result['collision'] and d['target_pose_error_max']<1e-5
  (z/f"probe-{split}-{i}.json").write_text(json.dumps(d,indent=2))
finally:probe.close()
