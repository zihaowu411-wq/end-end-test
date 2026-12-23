import os,sys,json,math,csv,subprocess
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
d=Path(os.environ["DIAG"])
j=Path(os.environ["JOB"])
runs=[47006,48012,48015,47002,48006,48010,48008,48009]
if len(sys.argv)==1:
 def run(s):
  with (d/f"center{s}.log").open("w") as f:
   r=subprocess.run([sys.executable,"-u",__file__,str(s)],stdout=f,stderr=subprocess.STDOUT)
  print(s,r.returncode,flush=True)
 with ThreadPoolExecutor(8) as pool:list(pool.map(run,runs))
 sys.exit()
from run_ground import GroundVehicleTracking,RecurrentPPO,torch
torch.set_num_threads(1)
s=int(sys.argv[1])
tag="paired16" if s>=48000 else "screen30"
ref=json.loads((j/tag/"details.json").read_text())["prior"]["episodes"][str(s)]
k,turn,enter,exit,_=ref["passages"][0]
n=int(round((exit+2)*20))
e=GroundVehicleTracking(d/f"z{s}","3C-rgb")
try:
 m=RecurrentPPO.load(j/'train/final.zip',device='cpu')
 import zipfile,io
 from copy import deepcopy
 def get(which):
  with zipfile.ZipFile(j/f'train/update-{which:04}.zip') as z:
   return torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
 q={8:get(8),30:get(30)}
 res=[]
 for c,head in [(30,30)]:
  m.policy.load_state_dict({key:q[c if 'features_extractor.' in key else head][key] for key in q[30]})
  # Diagnostic intervention estimated solely from the opposite four routes.
  bias=torch.tensor(np.load(d/'shift.npy')[runs.index(s)],dtype=torch.float32)
  handle=m.policy.pi_features_extractor.register_forward_hook(lambda module,inputs,value:value-bias)
  x,_=e.reset(seed=s);h=None
  rows=[]
  for i in range(n):
   a,h=m.predict(x,state=h,episode_start=np.array([i==0]),deterministic=True)
   x,r,end,to,v=e.step(a)
   rows.append(v)
   if end or to:break
  st=int(round(enter*20))-1; to_exit=int(round(exit*20))-1
  caught=any(all(t['valid'] and not t['target_in_tunnel'] for t in rows[i:i+5]) for i in range(to_exit,min(to_exit+40,len(rows))-4))
  inside=[t for t in rows[st:to_exit]]
  def avg(k):return float(np.mean([t[k] for t in inside]))
  out=dict(seed=s,turn=turn,cnn=c,body=head,caught=caught,
           exit_seen=len(rows)>to_exit,first_out=next((t['time'] for t in rows if not t['reward_in_fov']),None),
           yaw=math.degrees(avg("yaw_rate_radps")),left=avg("left_mps"),
           valid=sum(t['valid'] for t in rows)/sum(t["clear_los"] for t in rows),
           off=sum(not t['reward_in_fov'] for t in rows))
  print(out,flush=True)
  res.append(out)
  (d/f'center{s}.json').write_text(json.dumps(res))
finally:e.close()
