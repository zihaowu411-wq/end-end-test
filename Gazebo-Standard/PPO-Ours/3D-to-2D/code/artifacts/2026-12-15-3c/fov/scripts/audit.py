import os, csv, json, gzip, itertools, sys, math
from pathlib import Path
from statistics import median
from ground_tracking_env import GroundVehicleTracking,optical_lead_m
from corridors import STAGE_3C_RGB,altitude_for
root=Path(os.environ['JOB'])
old=Path(os.environ['ARCH'])/'holdout'
mode=sys.argv[1]
env=object.__new__(GroundVehicleTracking)
env.task_stage=STAGE_3C_RGB
env.nominal_lead_m=optical_lead_m(altitude_for(env.task_stage))
env.recover_fov=True
by_seed={}
files=sorted(old.glob("trace*.csv.gz")) if mode=="old" else [Path(p) for p in json.loads((root/"eval/summary.json").read_text())["files"]]
for p in files:
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
  for s,it in itertools.groupby(csv.DictReader(f),lambda r:int(r['seed'])):
   rows=list(it)
   assert s not in by_seed
   count=len(rows)
   def flags(name):return [r[name]=="True" for r in rows]
   inside=flags("reward_in_fov")
   clear=flags("clear_los")
   tracked=flags("tracked_los")
   failed=flags("failed")
   assert all((a and b)==c for a,b,c in zip(inside,clear,flags("visible")))
   diff=[]
   for i,r in enumerate(rows):
    info={k:float(r[k]) for k in ('view_error_m','yaw_error_rad','tracking_error_m','reward_center_score')}
    info.update(reward_in_fov=inside[i],failed=failed[i])
    rew=env.base_reward(info)-(0 if failed[i] else float(r["smooth_penalty"]))
    raw=float(r["reward"])
    if failed[i] or inside[i] or mode!='old':
     assert math.isclose(rew,raw,abs_tol=1e-6),(i,s,rew,raw)
    if not failed[i] and not inside[i]:
     old_reward=-.15-float(r['smooth_penalty'])
     if mode=='old':assert abs(raw-old_reward)<1e-6
     assert old_reward<rew<=-float(r['smooth_penalty'])
     diff.append(rew-old_reward)
   i=next((j for j,v in enumerate(inside) if not v and not failed[j]),None)
   back=next((j for j in range(i+1,count-4) if all(tracked[j:j+5])),None) if i!=None else None
   first_in=next((j for j in range(i+1,count-4) if all(inside[j:j+5])),None) if i!=None else None
   by_seed[s]=dict(frames=count,inside=sum(inside),outside=count-sum(inside),clear=sum(clear),
     blocked_in_fov=sum(a and not b for a,b in zip(inside,clear)),changed=len(diff),gain=sum(diff),
     lost_s=None if i==None else (i+1)/20,back_s=None if back==None else (back-i)/20,
     in_s=None if first_in==None else (first_in-i)/20,tracked=sum(tracked),failed=failed[-1])
assert set(by_seed)==set(range(48000,48100 if mode=='old' else 48016))
(root/f"{mode}-audit.json").write_text(json.dumps(by_seed,indent=2))
for n in sorted({16,len(by_seed)}):
 a=[by_seed[s] for s in range(48000,48000+n)]
 d={k:sum(e[k] for e in a) for k in ('frames','inside','outside','clear','blocked_in_fov','changed','tracked','gain','failed')}
 print(mode,n,d,'lost',sum(e['lost_s']!=None for e in a),'back in fov',sum(e['in_s']!=None for e in a),'recovered',sum(e['back_s']!=None for e in a))

