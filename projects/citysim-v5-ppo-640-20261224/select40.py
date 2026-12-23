"""Evaluate the preselected checkpoints on the full 128-route validation bank only."""
from datetime import datetime
from pathlib import Path
from statistics import mean
from collections import Counter
import time,os,sys,json,subprocess,hashlib,shutil,fcntl
import numpy as np
R=Path(__file__).resolve().parent
L=R/'logs';S=R/'results';V=R/'v5/scenes'
meta=json.loads((V/'MANIFEST.json').read_text())['files']['val']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(V/'val.npz')==meta['sha256'] and meta['count']==128
with np.load(V/'val.npz',allow_pickle=False) as b:
 seeds=b['seeds'].tolist()
 hashes=[hashlib.sha256(np.ascontiguousarray(np.r_[a,p.ravel()],dtype='<f8').tobytes()).hexdigest() for a,p in zip(b['starts'],b['poses'])]
 labels=['/'.join(row) for row in b['modes'].tolist()]
def read(f):return json.loads(f.read_text())
def write(p,d):
 tmp=p.with_suffix('.writing')
 tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
 tmp.replace(p)
def log(*items):print(datetime.now().astimezone().isoformat(timespec='seconds'),*items,flush=True)
def stopped():
 if (L/'stop-validation').exists():raise SystemExit(2)
def wait_for(n):
 if n==512:
  for r in range(4):
   while not (L/f'start-val-{r}.exit').exists() and not (L/f'start-val-{r}.pid').exists():time.sleep(1)
   while not (L/f'start-val-{r}.exit').exists():
    stopped()
    if not Path('/proc/'+(L/f'start-val-{r}.pid').read_text().strip()).exists():break
    time.sleep(8)
  return
 while not (S/f'round-{n:04d}.json').is_file():
  stopped()
  if (L/'train.exit').exists():raise RuntimeError(('missing model at train exit',n))
  time.sleep(10)
def run(n):
 f=S/f'val-{n:04d}'; f.mkdir(exist_ok=True)
 m=R/'restored/citysim-b/train-ppo/final.zip' if n==512 else S/f'round-{n:04d}.zip'
 h=sha(m);assert h==(read(S/'banks.json')['parent_sha256'] if n==512 else read(m.with_suffix('.json'))['sha256'])
 for attempt in range(1,4):
  if len(list(f.glob('episode-*.json')))==128:break
  stopped()
  k=8 if (S/'transfer/completed').exists() else 4
  log('VALIDATING',n,attempt,k)
  children=[]
  for r in range(k):
   with (f/f'worker-{r}.log').open('ab') as out:
    children.append(subprocess.Popen(['nice','-n','3',sys.executable,'-B','-u','validate40.py',str(n),str(r),str(k)],stdout=out,stderr=subprocess.STDOUT,cwd=R))
   time.sleep(1.0)
  codes=[p.wait() for p in children]
  if any(codes):log('retry if missing',n,codes)
 rows=[read(f/f'episode-{i:03d}.json') for i in range(128)]
 for i,x in enumerate(rows):
  assert x['route_id']==i and x['route_seed']==seeds[i] and x['route_mode']==labels[i]
  assert x['round']==n and h==x['model_sha256'] and x['bank_sha256']==meta['sha256']
  assert x['scenario_sha256']==hashes[i] and x['success']==(x['safe_complete'] and round(800*x['etr'])>=760)
  assert 0<x['steps']<=800 and (not x['safe_complete'] or x['steps']==800)
 keys='success safe_complete etr visible occluded gap_mae_m altitude_mae_m collision boundary distance_event early_stop steps'.split()
 def summary(rs):return {k:mean(x[k] for x in rs) for k in keys}
 entry=dict(round=n,split='val',seconds=40,planned_frames=800,required_frames=760,model=str(m),model_sha256=h,
            count=128,passed=sum(r['success'] for r in rows),summary=summary(rows),bank_sha256=meta['sha256'])
 groups={}
 for name,q in [('horizontal',0),('speed',1),('height',2)]:
  for label in sorted({s.split('/')[q] for s in labels}):
   subset=[r for r in rows if r['route_mode'].split('/')[q]==label]
   groups[name+'/'+label]=dict(count=len(subset),summary=summary(subset))
 write(f/'report.json',dict(**entry,groups=groups,rows=rows))
 log('SCORE',n,entry['passed'],'/128',entry['summary'])
 return entry
def key(row):
 s=row['summary']
 return (s['success'],s['etr'],s['safe_complete'],-s['collision'],s['visible'],-row['round'])
def main():
 with (L/'validation.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  records=[]
  for n in range(512,641,32):
   log('WAIT',n);wait_for(n)
   records.append(run(n))
   best=max(records,key=key)
   transferred=max(records[1:],key=key) if len(records)>1 else None
   write(S/'validation.json',dict(split='val',order=['success','etr','safe_complete','-collision','visible','-round'],checked=len(records),
     best_including_source=best,best_transfer=transferred,validation=records))
  for name,e in [('best-transfer',transferred),('best-including-source',best)]:
   tmp=S/(name+'.part');shutil.copyfile(e['model'],tmp);assert sha(tmp)==e['model_sha256'];tmp.replace(S/(name+'.zip'))
  write(S/'selection.json',read(S/'validation.json'))
  log('VALIDATION_COMPLETE',transferred['round'],best['round'])
if __name__=='__main__':main()
