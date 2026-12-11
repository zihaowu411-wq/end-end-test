import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from tracking_env import Pose,pillar_clearance
from multi_pillar_env import FreeFlightC2QuadTracking

work=Path(sys.argv[1])
repo=Path('/root/autodl-tmp/repos/end-end-test')
archive=repo/'artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2'
src=repo/'gazebo-occlusion-one-pillar/visual-tracking'
ref=json.loads((archive/'train-config.json').read_text())
panels=json.loads((work/'evaluation-panels.json').read_text())
reference=archive/'round-173.zip'
models={'round-173':reference}
models.update({f'{lr}-plus-{r:02d}':work/f'lr-{lr}'/f'post-round-{r:02d}.zip' for r in (8,16,24,32) for lr in ('1e-4','5e-5')})
common=['--stage','C2','--vehicle','quad','--ideal-velocity','--free-flight-3d','--observation','rgb',
        '--tracking-reward','safe-effective-tracking','--target-gap-m','2','--camera-resolution','256','144',
        '--transverse-clearance-shaping','--c2-route','mixed','--rtf','30']
status=work/'evaluation.status'

def jread(path):
    return json.loads(path.read_text())

def write(path,data):
    tm=path.with_suffix('.tmp')
    tm.write_text(json.dumps(data,indent=2)+'\n')
    tm.replace(path)

def section(label,name,group_id,scenes):
    parent=work/label/name
    parent.mkdir(parents=True,exist_ok=True)
    out=parent/f'part-{group_id:02d}'
    if (out/'evaluation.json').is_file(): return out
    seeds=[s['seed'] for s in scenes]
    env=dict(os.environ)
    env['C2_PANEL_SEEDS']=','.join(map(str,seeds))
    if label=='screening' and name=='round-173':
        env['C2_PANEL_CAPTURE']=json.dumps({
            s['seed']:int((s['obstacles'][0]['time_s']+3)/.05)
            for s in scenes if s['seed'] in panels['capture']
        })
    for retry in range(3):
        trial=parent/f'part-{group_id:02d}-attempt-{retry}-{time.time_ns()}'
        with trial.with_suffix('.log').open('w') as log:
            try:
                rc=subprocess.run([sys.executable,'-u',str(work/'evaluate_fixed_seeds.py'),*common,
                                   '--model',str(models[name]),'--first-seed',str(seeds[0]),'--episodes',str(len(seeds)),
                                   '--output',str(trial)], cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=1500).returncode
            except subprocess.TimeoutExpired:
                rc=124
        if rc==0 and (trial/'evaluation.json').is_file():
            trial.rename(out)
            print(f'{label} {name} seeds {seeds} finished',flush=True)
            return out
        print(f'{label} {name} seeds {seeds} retry {retry} (exit {rc})',flush=True)
        time.sleep(4)
    raise RuntimeError(f'Could not evaluate {name} on {seeds}')

def ready(name):
    path=models[name]
    return path.is_file() and (name=='round-173' or path.with_suffix('.json').is_file())

def evaluate_group(label,names):
    scenes=panels[label]
    batches=[scenes[i:i+2] for i in range(0,len(scenes),2)]
    expected={name:len(batches) for name in names}
    todo=[(name,i,b) for name in names for i,b in enumerate(batches)]
    active={}
    finished=defaultdict(dict)
    with ThreadPoolExecutor(max_workers=12) as pool:
        while todo or active:
            if (work/'training.status').is_file():
                train=(work/'training.status').read_text().strip()
            else:
                train='pending'
            if train=='error':
                raise RuntimeError("A training branch failed")
            limit=10 if train=='complete' else 5
            for f,(name,n) in list(active.items()):
                if f.done():
                    finished[name][n]=f.result()
                    del active[f]
                    if len(finished[name])==expected[name]:
                        review=measure(label,name,list(finished[name].values()))
                        write(work/label/name/'summary.json',review)
                        print('SUMMARY',label,name,json.dumps(review['summary']),flush=True)
            for task in list(todo):
                if len(active)>=limit: break
                name,n,group=task
                if ready(name):
                    f=pool.submit(section,label,name,n,group)
                    active[f]=(name,n)
                    todo.remove(task)
            status.write_text(f'{label} {sum(len(v) for v in finished.values())}/{len(names)*len(batches)} batches\n')
            if todo or active: time.sleep(5)
    return {name:jread(work/label/name/'summary.json') for name in names}

def geometry(row,e):
    x,y,yaw=row
    dx,dy=x-e['center'][0],y-e['center'][1]
    tangent_cross=-dx*e['sin']+dy*e['cos']
    along=dx*e['cos']+dy*e['sin']
    c,s=math.cos(e['yaw']),math.sin(e['yaw'])
    local=Pose(dx*c+dy*s,-dx*s+dy*c,yaw-e['yaw'])
    clearance=pillar_clearance(local,body_half_size=FreeFlightC2QuadTracking.collision_half_size,
                               pillar_half_size=tuple(e['half_size']))
    return along,e['side']*tangent_cross,clearance

def measure(label,name,parts):
    scenes={s['seed']:s for s in panels[label]}
    res=[]
    tracked={}
    for part in parts:
        raw=jread(part/'evaluation.json')
        assert raw['stage']=='C2' and Path(raw['model'])==models[name]
        assert all(raw[k]==ref[k] for k in ('reward','flight','target_route'))
        joined=defaultdict(list)
        with (part/'trace.csv').open(newline='') as src_csv:
            for row in csv.DictReader(src_csv):
                joined[int(row['seed'])].append(row)
        for e in raw['results']:
            seed=e['seed']
            s=scenes[seed]
            assert e['route_mode']==s['route'] and e['target_first_crossing_direction']==s['first_vertical'],(seed,e['target_first_crossing_direction'],s['first_vertical'])
            rows=joined[seed]
            assert len(rows)==e['steps'] and e['horizon_steps']==e['episode_duration_steps']
            a,b=ref['flight']['altitude_limits_m']
            z=float(rows[-1]['z']); altitude_breach=z<a or z>b
            full=not e['ended_early'] and not e['collision'] and e['steps']==e['horizon_steps']
            success=full and e['route_checkpoints_reached']==4 and e['valid']>=.95
            hit_side=None
            hit_obstacle=None
            if e['collision']:
                final=rows[-1]
                candidate=int(float(final['c2_active_pillar']))
                active=next((x for x in s['obstacles'] if x['pillar']==candidate),None)
                if active is not None and geometry(tuple(float(final[k]) for k in ('x','y','yaw')),active)[2]<1e-6:
                    hit_side=active['side'];hit_obstacle=candidate
            encounters=[]
            for d in s['obstacles']:
                theta=math.atan2(d['sin'],d['cos'])-d['yaw']
                extent=abs(math.cos(theta))*d['half_size'][0]+abs(math.sin(theta))*d['half_size'][1]+math.hypot(*FreeFlightC2QuadTracking.collision_half_size)
                near=[]; gate=[]
                for row in rows:
                    t=float(row['time'])
                    if not d['time_s']-12<=t<=d['time_s']+10:
                        continue
                    longitudinal,lateral,c=geometry(tuple(float(row[k]) for k in ('x','y','yaw')),d)
                    if abs(longitudinal+3)<.055 and abs(lateral)<3.5: gate.append((abs(longitudinal+3),t,lateral))
                    if abs(longitudinal)<extent+.10 and abs(lateral)<5:
                        near.append(c)
                g=min(gate) if gate else None
                if near:
                    side='left' if d['side']==1 else 'right'
                    encounters.append(dict(side=side,obstacle=d['pillar'],min_clearance_m=min(near),
                                           outward_at_gate_m=None if g is None else g[2],
                                           at_gate_s=None if g is None else g[1],
                                           collision=hit_obstacle==d['pillar']))
            result=dict(seed=seed,route=s['route'],first_side=s['first_side'],first_vertical=s['first_vertical'],
                        collision=e['collision'],hit_side=hit_side,altitude_breach=altitude_breach,success=success,
                        valid=e['valid'],visible=e['visible'],steps=e['steps'],horizon=e['horizon_steps'],
                        checkpoints=e['route_checkpoints_reached'],encounters=encounters)
            res.append(result)
    res.sort(key=lambda e:e['seed'])
    assert {e['seed'] for e in res}==set(scenes) and len(res)==len(scenes)
    summary=dict(episodes=len(res),successes=sum(e['success'] for e in res),
                 valid=mean(e['valid'] for e in res),collision=sum(e['collision'] for e in res),
                 altitude_breach=sum(e['altitude_breach'] for e in res),
                 collision_sides=dict(Counter('left' if e['hit_side']==1 else 'right' if e['hit_side']==-1 else 'unknown'
                                              for e in res if e['collision'])))
    for side in ('left','right'):
        obs=[a for e in res for a in e['encounters'] if a['side']==side]
        clear=[a['min_clearance_m'] for a in obs]
        offsets=[a['outward_at_gate_m'] for a in obs if a['outward_at_gate_m'] is not None]
        summary[side]=dict(encounters=len(obs),clearance_p10_m=float(np.quantile(clear,.1)) if clear else 0.0,
                           minimum_clearance_m=min(clear,default=0.0),mean_outward_at_gate_m=mean(offsets) if offsets else None)
    return dict(model=name,summary=summary,results=res)

def paired(base,trial):
    a={e['seed']:e for e in base['results']}
    b={e['seed']:e for e in trial['results']}
    assert a.keys()==b.keys()
    diff=dict(added_collisions=[n for n in a if b[n]['collision'] and not a[n]['collision']],
              added_altitude_breaches=[n for n in a if b[n]['altitude_breach'] and not a[n]['altitude_breach']],
              gained_successes=[n for n in a if b[n]['success'] and not a[n]['success']],
              lost_successes=[n for n in a if a[n]['success'] and not b[n]['success']])
    accepted=not diff['added_collisions'] and not diff['added_altitude_breaches'] and trial['summary']['successes']>=base['summary']['successes']
    return dict(**diff,accept=accepted)

def score(s):
    return (s['successes'],min(s[side]['clearance_p10_m'] for side in ('left','right')),s['valid'])

def main():
    screened=evaluate_group('screening',list(models))
    base=screened['round-173']
    comparisons={name:paired(base,x) for name,x in screened.items()}
    choice=max((name for name in screened if comparisons[name]['accept']),key=lambda name:score(screened[name]['summary']))
    result=dict(screening=screened,screening_comparisons=comparisons,screening_winner=choice)
    write(work/'c2-lr-comparison.json',result)
    if choice!='round-173':
        verified=evaluate_group('confirmation',['round-173',choice])
        check=paired(verified['round-173'],verified[choice])
        accepted=check['accept'] and score(verified[choice]['summary'])>=score(verified['round-173']['summary'])
        result.update(confirmation=verified,confirmation_comparison=check,final_model=choice if accepted else 'round-173')
    else:
        result.update(final_model='round-173')
    result['final_model_path']=str(models[result['final_model']])
    write(work/'c2-lr-comparison.json',result)
    status.write_text("complete\n")
    print('SELECTED',result['final_model'],flush=True)

if __name__=='__main__':
    try: main()
    except BaseException:
        status.write_text("error\n")
        raise

