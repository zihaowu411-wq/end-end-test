from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
import csv,hashlib,json,math,os,subprocess,time,zipfile

run=Path(__file__).resolve().parent
repo=Path('/root/autodl-tmp/repos/end-end-test')
cwd=repo/'gazebo-occlusion-one-pillar/visual-tracking'
archive=repo/'artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2'
model=archive/'round-173.zip'
out=run/'final-evaluation'
py='/opt/gazebo-visual-tracking/venv/bin/python'
common='--stage C2 --vehicle quad --ideal-velocity --free-flight-3d --observation rgb --tracking-reward safe-effective-tracking --target-gap-m 2 --target-visual-scale 1 --camera-resolution 256 144 --transverse-clearance-shaping --c2-route mixed --rtf 30'.split()
env=dict(os.environ,PYTHONPATH=str(cwd),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python')
def mark(s):
    (run/'c2-final-evaluation.status').write_text(s+'\n')
    print(datetime.now().astimezone().isoformat(timespec='seconds'),s,flush=True)

def read(path):
    return json.loads(path.read_text())

def part(index):
    saved=out/f'part-{index:02d}'
    if (saved/'evaluation.json').is_file():
        return saved
    seed=28400+5*index
    for attempt in range(3):
        trial=out/f'part-{index:02d}-attempt-{attempt}-{time.time_ns()}'
        with trial.with_suffix('.log').open('w') as log:
            try:
                rc=subprocess.run([py,'-u','evaluate.py',*common,'--model',str(model),'--episodes','5',
                    '--first-seed',str(seed),'--output',str(trial)],cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,
                    timeout=1800).returncode
            except subprocess.TimeoutExpired:
                rc=124
        if rc==0 and (trial/'evaluation.json').is_file():
            trial.rename(saved)
            print('Finished batch',seed,seed+4,flush=True)
            return saved
        print('Retry batch',seed,attempt,rc,flush=True)
        time.sleep(5+index%7)
    raise RuntimeError(trial)

def enrich(folder,cfg):
    data=read(folder/'evaluation.json')
    assert data['stage']=='C2' and data['model']==str(model)
    assert data['reward']==cfg['reward'] and data['flight']==cfg['flight'] and data['target_route']==cfg['target_route']
    rows={}
    with (folder/'trace.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            seed=int(r['seed'])
            t=rows.setdefault(seed,dict(count=0,min_clearance=math.inf))
            t['count']+=1
            t['min_clearance']=min(t['min_clearance'],float(r['pillar_clearance_m']))
            t['last']=r
    lower,upper=cfg['flight']['altitude_limits_m']
    for e in data['results']:
        t=rows[e['seed']]
        assert t['count']==e['steps'] and e['horizon_steps']==e['episode_duration_steps']
        last=t['last']
        z=float(last['z'])
        full=e['steps']==e['horizon_steps'] and not e['collision'] and not e['ended_early']
        label='collision' if e['collision'] else 'above_altitude_limit' if z>upper else 'below_altitude_limit' if z<lower else 'horizontal_boundary' if e['ended_early'] else 'completed'
        e.update(final_altitude_m=z,end_time_s=float(last['time']),min_pursuer_clearance_m=t['min_clearance'],
                 altitude_breach=z<lower or z>upper,safe_full_route=full,
                 success_at_95_percent=full and e['route_checkpoints_reached']==4 and e['valid']>=.95,end_reason=label)
    return data['results']

def stats(episodes):
    n=len(episodes)
    wins=sum(e['success_at_95_percent'] for e in episodes)
    return dict(episodes=n,successes=wins,success_rate=wins/n,valid_rate=mean(e['valid'] for e in episodes),
                collisions=sum(e['collision'] for e in episodes),altitude_boundaries=sum(e['altitude_breach'] for e in episodes),
                above_altitude_limit=sum(e['final_altitude_m']>4.7 for e in episodes),
                below_altitude_limit=sum(e['final_altitude_m']<1.3 for e in episodes),
                safe_full_routes=sum(e['safe_full_route'] for e in episodes),
                all_checkpoints=sum(e['route_checkpoints_reached']==4 for e in episodes),
                visible_rate=mean(e['visible'] for e in episodes),end_reasons=dict(Counter(e['end_reason'] for e in episodes)))

def main():
    mark('preflight')
    cfg=read(archive/'train-config.json')
    candidate=read(archive/'training-candidates.json')['training_candidates']['training_tracking']
    baseline=read(archive/'evaluation-512.json')
    assert candidate['training_window']['rollout_policy_completed_rounds']==173
    assert hashlib.sha256(model.read_bytes()).hexdigest()==candidate['sha256']
    assert baseline['first_seed']==28400 and baseline['last_seed']==28499
    assert cfg['stage']=='C2' and cfg['steps']==512*8*256 and cfg['environments']==8 and cfg['rollout_steps']==256
    assert [cfg['reward'][k] for k in ('distance_weight','center_weight','vertical_center_weight')]==[.4,.3,.3]
    with zipfile.ZipFile(model) as z:
        assert z.testzip() is None and json.loads(z.read('data'))['num_timesteps']==candidate['cumulative_sample_count_in_saved_checkpoint']
    mark('evaluating-final')
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks=[]
        for index in range(20):
            tasks.append(pool.submit(part,index))
            time.sleep(.65)
        folders=[f.result() for f in tasks]
    episodes=sorted([e for f in folders for e in enrich(f,cfg)],key=lambda e:e['seed'])
    assert [e['seed'] for e in episodes]==list(range(28400,28500))
    old_episodes=sorted(baseline['results'],key=lambda e:e['seed'])
    assert [e['seed'] for e in episodes]==[e['seed'] for e in old_episodes]
    for a,b in zip(old_episodes,episodes):
        assert all(a[k]==b[k] for k in ('route_mode','horizon_steps','target_first_crossing_direction')),b['seed']
        for c,d in zip(a['target_crossings'],b['target_crossings']):
            assert all(math.isclose(c[k],d[k],rel_tol=1e-8,abs_tol=1e-7) for k in ('time_s','altitude_m','vertical_speed_mps')),b['seed']
    paired=dict(gained=[b['seed'] for a,b in zip(old_episodes,episodes) if not a['success_at_95_percent'] and b['success_at_95_percent']],
                lost=[b['seed'] for a,b in zip(old_episodes,episodes) if a['success_at_95_percent'] and not b['success_at_95_percent']])
    r=dict(stats(episodes),stage='C2',rounds=173,new_environment_steps=173*2048,deterministic=True,first_seed=28400,last_seed=28499,
        paired_vs_final_512=paired,prior_final_512=dict(successes=baseline['successes'],valid_rate=baseline['valid_rate'],
        collisions=baseline['collisions'],altitude_boundaries=baseline['altitude_boundaries'],routes=baseline['routes']),
        model=str(model),model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),source_training_config=cfg,
        success_definition='complete entire route, pass all four checkpoints, no terminal collision or boundary, effective tracking >= 95%',
        routes={mode:stats([e for e in episodes if e['route_mode']==mode]) for mode in ('weave','figure-eight')},results=episodes)
    (out/'c2-round-173-evaluation.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ('source_training_config','results')}),flush=True)
    mark('complete')

try:
    main()
except Exception:
    mark('evaluation-error')
    raise

