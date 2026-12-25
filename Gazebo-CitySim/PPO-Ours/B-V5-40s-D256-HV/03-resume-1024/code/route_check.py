from pathlib import Path
import numpy as np,json
def draw(r):
 r.uniform(.6,.95,4)
 r.choice([-1,1]);r.uniform(.11,.20)
 route=int(r.integers(4096))
 start=0
 while start<800:
  start+=int(r.integers(60,81));r.uniform(20.,100.)
 r.uniform(.9,1.1);r.choice((-1.,1.));r.uniform(10.,14.)
 return route
eps=[json.loads(line) for line in Path('parent/episodes.jsonl').read_text().splitlines()]
initial=json.loads(Path('parent/initial_samplers.json').read_text())
assert len(eps)==1452 and all(1048576<x['training_step']<=2097152 for x in eps)
records=[]
for i in range(8):
 r=np.random.default_rng(17+i)
 assert initial[i]['worker']==i and initial[i]['valid']
 r.bit_generator.state=initial[i]['state']
 ids=[x['route_id'] for x in eps if x['worker']==i]
 got=[draw(r) for _ in ids]
 print('worker',i,len(ids),'match',sum(a==b for a,b in zip(ids,got)),ids[:3],got[:3])
 assert got==ids and got[0]==initial[i]['next_id']
 interrupted_steps=131072-sum(x['steps'] for x in eps if x['worker']==i)
 assert 0<interrupted_steps<800
 skip=draw(r)
 state=r.bit_generator.state
 records.append(dict(state=state,worker=i,checked=len(ids),valid=(ids==got),interrupted=skip,next_id=draw(r)))
if all(q['valid'] for q in records):
 Path('parent/routes_resume.json').write_text(json.dumps(records,indent=2))
 print('ALL_SAMPLER_STATES_VERIFIED',len(eps))

