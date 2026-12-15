from pathlib import Path
import os, math, csv, json,itertools
import numpy as np
from collections import Counter
root=Path(os.environ['JOB'])
def wrap(x):return math.remainder(x,2*math.pi)
def avg(x):return sum(x)/max(len(x),1)
def get(r):
 data={}
 for p in json.loads((r/'summary.json').read_text())['files']:
  with open(p) as f:
   for s,g in itertools.groupby(csv.DictReader(f),lambda r:r['seed']):
    rows=list(g)
    data[s]={k:np.array([float(v[k]) for v in rows]) for k in ('yaw','left_mps','yaw_rate_radps','camera_u','target_yaw','distance','forward_mps','camera_v','x','y','target_x','target_y')}
 return data
result=[]
for label in ['screen30','paired16']:
 if not (root/label/'details.json').exists():continue
 q=json.loads((root/label/'details.json').read_text())
 data=[get(Path(os.environ[var])/label) for var in ['PRIOR','JOB']]
 for seed,e in q['joint']['episodes'].items():
  lost=e['first_off_camera']
  for kind,deg,t,exit_,ok in e['passages']:
   if (lost is not None and lost<t) or e['steps']/20<t:continue
   fail=lost is not None and t<=lost<=exit_+2.
   sign=1 if deg>0 else -1 if deg<0 else 0
   r=dict(seed=seed,kind=kind,deg=deg,start=t,end=exit_,lost=lost,first_miss=fail,prior_pass=q['prior']['episodes'][seed]['passed'], ok=ok)
   if fail:
    i=int(round(t*20))-1
    j=int(round(lost*20))-1
    for name,x in zip(['prior','joint'],data):
     vals=x[seed]
     if len(vals['yaw'])<=j:continue
     zz=slice(i,j+1)
     yaw=vals['yaw'];s=slice(max(i,j-19),j+1)
     a=math.atan2(vals['target_y'][j]-vals['y'][j],vals['target_x'][j]-vals['x'][j])
     r[name]=dict(turn_deg=math.degrees(wrap(yaw[j]-yaw[i])),
          target_turn_deg=math.degrees(wrap(vals['target_yaw'][j]-vals['target_yaw'][i])),
          yaw_rate_deg_s=math.degrees(avg(vals['yaw_rate_radps'][zz])),
          yaw_last_second=math.degrees(avg(vals['yaw_rate_radps'][s])),
          left_mps=avg(vals['left_mps'][zz]),left_last_second=avg(vals['left_mps'][s]),
          fwd_mps=avg(vals['forward_mps'][zz]),bearing_deg=math.degrees(wrap(a-yaw[j])),
          u=vals['camera_u'][j],v=vals['camera_v'][j],d=vals['distance'][j])
   result.append(r)
print('entered before first loss: (first turn, loss within 2s after exit or earlier)',Counter(('L' if r['deg']>0 else 'R' if r['deg']<0 else '-',r['first_miss']) for r in result))
for r in result:
 if r['first_miss']:
  print(r['seed'],r['kind'],r['deg'],r['prior_pass'], 'prior -> now: turn, left, LOS angle, u, v',[[round(r[k][v],2) for v in ('turn_deg','left_mps','bearing_deg','u','v')] for k in ['prior','joint'] if k in r])
(root/'first-miss.json').write_text(json.dumps(result,indent=2))

