import os,time,json,sys,zipfile,shutil,fcntl,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
runroot=here.parent
src=runroot/'source/projects/3d-to-2d'
os.environ.update(PYTHONPATH=str(src),PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(src))
from course_select import run,digest,pick
from course_metrics import aggregate
from mixed_course import config
from corridors import STAGE_3C_RGB as stage,SECONDS
pool=[38,16,30,8,1,256,320,512]
folder=runroot/'stage3'
def save(path,obj):
 t=path.with_suffix('.tmp')
 t.write_text(json.dumps(obj,indent=2)+'\n')
 t.replace(path)
def mark(s):
 print(time.strftime('%F %T'),s,flush=True)
 (here/'status').write_text(s+'\n')
def model(u):return folder/('update-%04d.zip'%u)
def report(u,z):
 print('u',u,'passed',z['passed'],'/',z['episodes'],'complete',z['complete'],'tracking',round(z['tracking'],5),'view',round(z['visibility'],5),'rec',z['regained'],'/',z['exits'],flush=True)
def test(u,step,seed,n):
 dest=here/step/('u%04d'%u)
 mark('%s u%04d'%(step,u))
 z=run(here,stage,model(u),dest,seed,n,8)
 report(u,z)
 return json.loads((dest/'summary.json').read_text())
def main():
 assert config()['geometry_version']=='3c_tight_v2' and SECONDS[stage]==100 and stage=='3C-rgb'
 assert (runroot/'status').read_text().strip()=='trained'
 parent=json.loads((runroot/'parent.json').read_text())
 for u in pool:
  with zipfile.ZipFile(model(u)) as f:
   assert json.loads(f.read('data'))['num_timesteps']==parent['steps']+u*2048
   assert f.testzip() is None
 save(here/'protocol.json',dict(stage=stage,version=config(),updates=pool,screen=[47000,47007],extra=[47008,47023],finalists=2,holdout=[48000,48099],deterministic=True,rank='course_select.pick'))
 scores={u:test(u,'screen',47000,8) for u in pool}
 finalists=sorted(pool,key=lambda u:pick(scores[u]['summary']),reverse=True)[:2]
 mark('finalists '+str(finalists))
 combined={}
 for u in finalists:
  more=test(u,'extra',47008,16)
  files=scores[u]['files']+more['files']
  a=aggregate([Path(x) for x in files],stage)
  assert sorted(x['seed'] for x in a['episodes'])==list(range(47000,47024))
  combined[u]=a['summary']
  report(u,combined[u])
 winner=max(finalists,key=lambda u:pick(combined[u]))
 chosen=model(winner)
 dest=here/'best.zip'
 if not dest.exists():shutil.copy2(chosen,dest)
 assert digest(chosen)==digest(dest)
 save(here/'selection.json',dict(winner=winner,model=str(chosen),sha256=digest(chosen),screen={u:s['summary'] for u,s in scores.items()},validation=combined))
 mark('holdout u%04d'%winner)
 z=run(here,stage,dest,here/'holdout',48000,100,8)
 report(winner,z)
 results=json.loads((here/'holdout/summary.json').read_text())
 assert len(results['episodes'])==100 and digest(dest)==results['sha256']==digest(chosen)
 assert all(e['plan']==2000 for e in results['episodes'])
 mark('complete')
if __name__=='__main__':
 with (here/'job.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:main()
  except Exception:
   traceback.print_exc()
   mark('error')
   sys.exit(1)
