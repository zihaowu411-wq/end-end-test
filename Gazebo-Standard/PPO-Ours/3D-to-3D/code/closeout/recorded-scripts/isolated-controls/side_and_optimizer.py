import csv,io,tarfile,sys,json,math,gzip,re
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean,median
import numpy as np
from c2_layout import sample_layout
from quad_tracking_env import TARGET_CUBE_SIDE_M

dest,previous,best=(Path(v) for v in sys.argv[1:])
archive=Path('/root/autodl-tmp/repos/end-end-test/artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2')
a=json.loads((best/'c2-round-173-evaluation.json').read_text())
b=json.loads((archive/'evaluation-512.json').read_text())
prev=json.loads((previous/'degradation-diagnostic.json').read_text())
planned=defaultdict(dict)
for seed in range(28400,28500):
    rng=np.random.default_rng(seed)
    rng.uniform(.60,.95,4)
    rng.choice([-1,1])
    rng.uniform(.11,.20)
    layout=sample_layout(rng,.05,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',require_interior_encounters=True)
    for n,e in enumerate(layout.encounters,1):
        p=layout.pillars[e.pillar_index]
        yaw=float(layout.yaw[e.sample_index])
        left=np.array([-math.sin(yaw),math.cos(yaw)])
        position=layout.xy[e.sample_index]-np.array([p.x,p.y])
        side=int(np.sign(position@left))
        planned[seed][e.pillar_index+1]=(side,layout.kind,n)
assert len(planned)==100 and all(len(v)==4 for v in planned.values())

def consume(files,report):
    for stream in files:
        for row in csv.DictReader(stream):
            seed=int(row['seed']); idx=int(float(row['c2_active_pillar']))
            if idx<1 or float(row['transverse_side_weight'])<.99:
                continue
            key=(seed,idx)
            if key not in report:
                side=int(float(row['transverse_side']))
                assert side in (-1,1) and idx in planned[seed]
                p=planned[seed][idx]
                report[key]={'side':side,'planned_side':p[0],'route':p[1],'encounter':p[2],'first_full_time':float(row['time'])}
            report[key]['last_time']=float(row['time'])
            report[key]['collision']=row['collision']=='True'
            report[key]['terminal_clearance']=float(row['pillar_clearance_m'])
actual={'173':{},'512':{}}
def best_streams():
    for p in sorted(best.glob('part-??/trace.csv')):
        with p.open(newline='') as stream: yield stream
def final_streams():
    with tarfile.open(archive/'evaluation-traces.tar.gz','r|gz') as f:
        for member in f:
            if member.isfile() and member.name.endswith('/trace.csv'):
                with io.StringIO(f.extractfile(member).read().decode('utf-8'),newline='') as stream: yield stream
consume(best_streams(),actual['173'])
consume(final_streams(),actual['512'])
impact={str(k):[] for k in ('173','512')}
for k,summary in [('173',a),('512',b)]:
    for e in summary['results']:
        if not e['collision']: continue
        key=[key for key,r in actual[k].items() if key[0]==e['seed'] and r['collision']]
        assert len(key)==1,(k,e['seed'],key)
        seed,idx=key[0]; hit=actual[k][seed,idx]
        impact[k].append(dict(seed=seed,active_pillar=idx,side=hit['side'],route=hit['route'],encounter=hit['encounter'],
                              matches_layout_side=hit['side']==hit['planned_side']))
assert len(impact['512'])==23 and len(impact['173'])==1
def tally(pairs,value):
    result=Counter()
    for side,route,n in pairs:
        result['all',str(side)]+=value
        result[route,str(side)]+=value
        result['encounter_'+str(n),str(side)]+=value
    return {a:{s:result[a,s] for s in ('1','-1')} for a in ('all','weave','figure-eight','encounter_1','encounter_2','encounter_3','encounter_4')}
sides={}
for k in actual:
    checks=actual[k].values()
    sides[k]={'confirmed':tally(((x['side'],x['route'],x['encounter']) for x in checks),1),
              'matches_planned_side_count':sum(x['side']==x['planned_side'] for x in checks),
              'collisions':tally(((x['side'],x['route'],x['encounter']) for x in impact[k]),1),
              'collision_items':impact[k]}
planned_counts=tally((x for p in planned.values() for x in p.values()),1)
lines=gzip.open(archive/'train.log.gz','rt').read().splitlines()
keys={'approx_kl','clip_fraction','entropy_loss','explained_variance','std','learning_rate','n_updates','ep_len_mean','ep_rew_mean'}
log={}; train={}; i=0; stopped={}
for line in lines:
    match=re.match(r'\|\s*(\w+)\s*\|\s*([\d.e+-]+)\s*\|',line)
    if match:
        name,v=match.groups()
        if name=='iterations': i=int(v)
        elif name in keys: log.setdefault(i,{})[name]=float(v)
    stop=re.search(r'Early stopping at step (\d+) due to reaching max kl: ([.\d]+)',line)
    if stop: stopped[i]=[int(stop[1]),float(stop[2])]
    sampling=re.search(r'steps=(\d+) mean_return_20=([\d.\-]+) training_valid_rate=([\d.]+)% training_visible_rate=([\d.]+)% training_collisions=(\d+)/(\d+) training_passed_episodes=(\d+)/(\d+)',line)
    if sampling:
        step,r,v,u,c,m,p,n=sampling.groups()
        if int(m)==20:
            completed=(int(step)-2637824-1)//2048
            train[completed]=[int(step),float(r),float(v),float(u),int(c),int(p)]
def summary(start,end):
    stats=[log[n] for n in range(start+1,end+1) if n in log]
    cut=[stopped[n] for n in range(start,end+1) if n in stopped]
    return {'mean':{k:mean(s[k] for s in stats if k in s) for k in sorted(keys) if any(k in s for s in stats)},
            'stops':len(cut),'before_second_epoch':sum(c[0]==0 for c in cut),
            'stops_kl_above_point_1':sum(c[1]>.1 for c in cut)}
metrics={f'{n}-{m}':summary(n,m) for n,m in [(1,173),(174,224),(225,280),(281,370),(371,440),(441,512)]}
out={'planned_sides':planned_counts,'observed_sides':sides,'log_stages':metrics,
     'training_snapshots':{k:{'last20':train.get(k),'post_update_metrics':log.get(k+1),'early_stop_this_round':stopped.get(k)} for k in [64,140,173,200,225,258,322,353,384,396,406,420,428,463,496,511]},
     'last20_columns':['steps','mean_return','effective_tracking_pct','visibility_pct','collision_count','passed_count']}
(dest/'side-and-optimizer.json').write_text(json.dumps(out,indent=2)+'\n')
print('planned',planned_counts,flush=True)
for k,x in sides.items():
    print(k,{a:b for a,b in x.items() if a!='collision_items'},flush=True)
for k,x in metrics.items(): print(k,x,flush=True)

