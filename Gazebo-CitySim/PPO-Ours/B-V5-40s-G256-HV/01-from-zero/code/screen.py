"""Screen new checkpoints on V5 val 100-127, confirm winner on val 0-99."""
import sys, time, os, shutil, subprocess, fcntl, gc, math
from statistics import mean
from pathlib import Path
import select100 as ev

R,L,S=ev.R,ev.L,ev.S
P=ev.read(R/'provenance/plan.json')
ROUNDS=P['screen_rounds']
IDS=list(range(100,128))
SCREEN=S/'screen-28'
NUM=14
assert R==Path(os.environ['runroot']) and R==Path(P['root'])
assert ROUNDS==list(range(16,513,16))
assert P['screen_ids']==[100,127] and P['eval_ids']==[0,99]
assert len(set(ev.hashes))==128 and len(set(ev.seeds))==128
assert P['order']==['success','etr','safe_complete','-collision','visible','-round']
def state(name,**kv):
 ev.write(L/'pipeline-status.json',dict(phase=name,time=time.time(),**kv))
 ev.log(name,kv)
def checkpoint(n):
 f=S/f'round-{n:04d}.zip'
 md=ev.read(f.with_suffix('.json'))
 assert md['round']==n and md['steps']==n*2048 and ev.sha(f)==md['sha256']
 return md['sha256']
def file(n,i):
 return SCREEN/f'round-{n:04d}'/f'episode-{i:03d}.json'
def check(x,n,i,sha):
 assert x['round']==n and x['model_sha256']==sha and x['bank_sha256']==ev.meta['sha256']
 assert x['route_id']==i and x['scenario_sha256']==ev.hashes[i] and x['route_seed']==ev.seeds[i] and x['route_mode']==ev.labels[i]
 assert 0<x['steps']<=800 and 0<=x['etr']<=x['visible']<=x['steps']/800
 assert not x['safe_complete'] or (x['steps']==800 and not (x['collision'] or x['boundary'] or x['distance_event']))
 assert x['success']==(x['safe_complete'] and round(800*x['etr'])>=760)
 assert all(math.isfinite(x[k]) for k in ('gap_mae_m','altitude_mae_m','etr','visible'))
def worker(rank,probe=False):
 import torch
 from v5ppo import CityV5PPO,source,checked,RecurrentPPO,UNIT
 from score40 import trial
 torch.set_num_threads(1)
 torch.set_num_interop_threads(1)
 env=None
 try:
  for n in ([ROUNDS[0]] if probe else ROUNDS):
   ids=[100] if probe else [i for i in IDS[rank::NUM] if not file(n,i).exists()]
   if not ids:continue
   ev.stopped()
   sha=checked(n)
   model=RecurrentPPO.load(source(n),device='cuda')
   assert model.num_timesteps==n*UNIT and model.policy.lstm_actor.hidden_size==256
   assert model.policy.features_extractor.fusion[0].in_features==2560
   assert model.policy.features_extractor.__class__.__name__=='SpatialMultiScaleFollowingCNN'
   assert sum(t.numel() for t in model.policy.parameters())==1753549
   if env is None:
    env=CityV5PPO((L if probe else SCREEN)/f'sim-{rank}-{os.getpid()}','val')
   for i in ids:
    ev.stopped()
    x=trial(env,model,i)
    x.update(model_sha256=sha,bank_sha256=env.bank_sha256,round=n)
    check(x,n,i,sha)
    if not probe:ev.write(file(n,i),x)
    print('SCREEN' if not probe else 'PIPELINE_PROBE_OK',n,i,x['steps'],x['success'],x['etr'],flush=True)
   del model
   gc.collect()
 finally:
  if env is not None:env.close()
def missing():
 return [(n,i) for n in ROUNDS for i in IDS if not file(n,i).exists()]
def collect():
 SCREEN.mkdir(exist_ok=True)
 for n in ROUNDS:
  checkpoint(n)
  file(n,100).parent.mkdir(exist_ok=True)
 for attempt in range(1,4):
  remaining=missing()
  if not remaining:break
  ev.stopped()
  state('SCREENING',attempt=attempt,remaining=len(remaining),workers=NUM)
  jobs=[]
  for rank in range(NUM):
   if not any(i in IDS[rank::NUM] for n,i in remaining):continue
   with (SCREEN/f'worker-{rank}.log').open('ab') as log:
    jobs.append(subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(rank)],
       cwd=R,stdout=log,stderr=subprocess.STDOUT))
   time.sleep(1.25)
  codes=[job.wait() for job in jobs]
  ev.log('SCREEN_WORKERS_EXIT',codes)
 if missing():raise RuntimeError(('Incomplete screening',missing()[:12]))
def choose():
 keys='success safe_complete etr visible occluded gap_mae_m altitude_mae_m collision boundary distance_event early_stop steps'.split()
 records=[]
 for n in ROUNDS:
  sha=checkpoint(n)
  rows=[ev.read(file(n,i)) for i in IDS]
  for i,x in zip(IDS,rows):check(x,n,i,sha)
  records.append(dict(round=n,model_sha256=sha,count=len(rows),passed=sum(x['success'] for x in rows),
     summary={k:mean(x[k] for x in rows) for k in keys}))
 ranked=sorted(records,key=ev.key,reverse=True)
 best=ranked[0]
 ev.write(SCREEN/'ranking.json',dict(split='val',ids=IDS,order=P['order'],rounds=ROUNDS,ranked=ranked))
 n=best['round']
 dst=S/'best.zip'
 src=S/f'round-{n:04d}.zip'
 if not dst.exists():
  tmp=dst.with_suffix('.copying')
  shutil.copyfile(src,tmp)
  assert ev.sha(tmp)==best['model_sha256']
  tmp.replace(dst)
 assert ev.sha(dst)==best['model_sha256']
 ev.write(S/'best.json',dict(**best,selection_split='val',selection_ids=IDS,selection_order=P['order'],source=str(src)))
 state('SELECTED',winner=n,screen_success=best['passed'],screen_etr=best['summary']['etr'])
 return best
def main():
 assert (S/'training/completed').is_file() and (L/'train.exit').read_text().strip()=='0'
 assert checkpoint(512)==ev.sha(S/'training/final.zip')
 assert ev.read(S/'training/config.json')==ev.read(R/'provenance/expected-config.json')
 with (L/'validation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  ev.stopped()
  collect()
  best=choose()
  n=best['round']
  ev.stopped()
  state('CONFIRMING',winner=n,validation_ids=[0,99])
  result=ev.run(n)
  assert result['model_sha256']==best['model_sha256'] and result['count']==100 and result['route_range']==[0,99]
  report=ev.read(S/f'val-{n:04d}/report-100.json')
  assert len(report['rows'])==100
  for i,x in enumerate(report['rows']):check(x,n,i,best['model_sha256'])
  ev.write(S/'validation-100.json',dict(split='val',order=P['order'],checked=1,selection=best,
    selection_ids=IDS,best_among_evaluated=result,validation=[result]))
  state('COMPLETE',winner=n,success=result['passed'],count=result['count'],summary=result['summary'])
if __name__=='__main__':
 if len(sys.argv)==3 and sys.argv[1]=='worker':worker(int(sys.argv[2]))
 elif sys.argv[1:]==['probe']:worker(0,True)
 elif len(sys.argv)==1:main()
 else:raise ValueError(sys.argv)
