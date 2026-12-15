import time,os,json,hashlib
from pathlib import Path
from course_select import run, digest
from mixed_course import new_mixed_route
from corridors import STAGE_3C_RGB
import numpy as np,math
job=Path(os.environ["JOB"])
arc=Path(os.environ["ARCH"])
train=job/'train'
def score(label,model,seed,n,workers,ref):
    dest=job/label
    print('start',label,time.ctime(),flush=True)
    summary=run(job,STAGE_3C_RGB,model,dest,seed,n,workers)
    def load(f):return {p['seed']:p for p in json.loads(f.read_text())['episodes'] if seed<=p['seed']<seed+n}
    ref=Path(os.environ['PRIOR'])/label/'summary.json'
    before=load(ref)
    now=load(dest/'summary.json')
    assert len(before)==len(now)==n
    def plan(e):return [(p['enter'],p['exit'],p['portal'],p['kind']) for p in e['passages']]
    def verify(r):
        for d in dest.glob('batch-*/config.json'):
            cfg=json.loads(d.read_text())
            assert cfg['right_angle_radius_m']==1.5 and not cfg["radius_curriculum"] and not cfg["joint_curriculum"]
            assert cfg['reward']==json.loads((arc/'config.json').read_text())['reward']
    verify(now)
    sharp={}
    for s in now:
        assert plan(now[s])==plan(before[s])
        r=new_mixed_route(np.random.default_rng(s))
        if r.tunnel_modes[2]=='through' and abs(r.tunnels[2].turns[0])==math.pi/2:
            sharp[s]=float(np.degrees(r.tunnels[2].turns[0]))
    def stats(e):
        def total(k):return sum(p[k] for p in e.values())
        events=[v for row in e.values() for v in row['passages']]
        corners=[p for s in sharp for p in e[s]['passages'] if p['portal']==2]
        return dict(passed=total('passed'),n=len(e),complete=total('complete'),
               tracking=total('tracked')/total('clear'),visibility=total('visible')/total('clear'),
               coverage=total('tracked')/(total('clear')+total('unobserved')),
               bounds=total('out_of_bounds'),collisions=total('collision'),height=total('altitude_fault'),
               planned=len(events),reached=sum(p['reached'] for p in events),regained=sum(p['success'] for p in events),
               s_planned=sum(v['kind']=='s' for v in events),s_exits=sum(v['reached'] and v['kind']=='s' for v in events),
               s_regained=sum(v['success'] and v['kind']=='s' for v in events),
               corners=len(corners),corner_reached=sum(p['reached'] for p in corners),
               corner_recovered=sum(p['success'] for p in corners),corner_episodes_passed=sum(e[s]['passed'] for s in sharp))
    result=dict(label=label,seed=seed,baseline=stats(before),curriculum=stats(now),sharp=sharp,
                better=[s for s in now if now[s]['passed'] and not before[s]['passed']],
                worse=[s for s in now if not now[s]['passed'] and before[s]['passed']])
    (dest/'pair.json').write_text(json.dumps(result,indent=2))
    print('done',label,time.ctime(),result,flush=True)
def gate(model):
    while not model.is_file():
        if (job/'status').read_text().strip()=='failed':raise RuntimeError("training failed")
        time.sleep(4)
for n in [8,16,30]:
    model=train/f'update-{n:04}.zip'
    gate(model)
    ref=arc/f'validation/screen/u{n:04}/summary.json'
    assert json.loads(ref.read_text())['sha256']==digest(arc/('best.zip' if n==8 else f'screened/update-{n:04}.zip'))
    score(f'screen{n}',model,47000,8,4 if n<30 and not (train/'final.zip').exists() else 8,ref)
gate(train/'final.zip')
score('paired16',train/'final.zip',48000,16,8,arc/'holdout/summary.json')
print('evaluation complete',time.ctime(),flush=True)

