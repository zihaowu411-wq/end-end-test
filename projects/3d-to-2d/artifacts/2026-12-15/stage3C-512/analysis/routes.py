from pathlib import Path
import json,time,math
import numpy as np
from corridors import new_route,STAGE_3C_RGB as stage
base=Path(__file__).resolve().parent
cases={}
for seed in [*range(47000,47024),*range(48000,48100)]:
 r=new_route(stage,np.random.default_rng(seed))
 assert len(r.xy)==2001
 events=[]
 for k,portal in enumerate(r.tunnels):
  ids=np.flatnonzero(portal.membership(r.xy[1:]))
  if not len(ids):continue
  assert np.all(np.diff(ids)==1)
  delta=math.degrees(portal.turns[0])
  bend='left' if delta>0 else 'right' if delta<0 else 'straight'
  label='line' if k==0 else 'normal' if k==1 else ('90-'+bend if abs(delta)==90 else 'sharp') if k==2 else 's'
  events.append(dict(portal=k,group=label,dir=bend,deg=delta,m=float(portal.width),start=int(ids[0]),end=int(ids[-1]+1)))
 events.sort(key=lambda a:a['start'])
 assert 2<=len(events)<=4 and len(r.loops)==2
 cases[seed]=events
 if seed in (47007,47023,48099):
  (base/'routes.json').write_text(json.dumps(cases,indent=1))
  print(time.strftime('%T'),seed,len(cases),flush=True)

