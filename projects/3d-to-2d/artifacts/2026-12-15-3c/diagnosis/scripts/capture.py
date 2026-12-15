import os,sys,json,math,csv,subprocess
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
d=Path(os.environ["DIAG"])
j=Path(os.environ["JOB"])
runs=[47006,48012,48015,47002,48006,48010,48008,48009]
if len(sys.argv)==1:
 def run(s):
  with (d/f"cap{s}.log").open("w") as f:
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
e=GroundVehicleTracking(d/f"cam{s}","3C-rgb")
try:
 m=RecurrentPPO.load(Path(os.environ["PRIOR"])/'train/final.zip',device="cpu")
 x,_=e.reset(seed=s);h=None
 ims=[];rows=[]
 for i in range(n):
  ims.append(x.copy())
  a,h=m.predict(x,state=h,episode_start=np.array([i==0]),deterministic=True)
  x,r,end,to,q=e.step(a)
  rows.append([*a,q["time"],q["reward_in_fov"],q["visible"],q["tracking_error_m"],q["camera_u"],q["camera_v"]])
  if end or to:break
 np.savez(d/f'cam{s}.npz',ims=ims,rows=rows,turn=turn,enter=enter,exit=exit)
 print(s,len(ims),turn,enter,exit,np.array(ims).shape,flush=True)
finally:e.close()
