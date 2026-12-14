"""Render deterministic Gazebo replays of held-out evaluation, verifying per-frame alignment."""
import os,time,sys,json,subprocess,hashlib,traceback,shutil,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parent
src=p.parent/'source/projects/3d-to-2d'
os.environ.update(PYTHONPATH=str(src),PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
results=p/'holdout/summary.json'
report=json.loads(results.read_text())
win=json.loads((p/'selection.json').read_text())
update=win['winner']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(p/'best.zip')==sha(Path(win['model']))==win['sha256']==report['sha256']
assert report['stage']=='3C-rgb' and len(report['episodes'])==100
selected=list(map(int,sys.argv[1:]))
assert len(set(selected))==len(selected) and len(selected)>0
rs={e['seed']:e for e in report['episodes']}
assert all(s in rs for s in selected)
dir=p/'films'
dir.mkdir(exist_ok=True)
output=p/'deliver'
output.mkdir(exist_ok=True)
def render(seed):
 for k in range(3):
  out=dir/f'{seed}-r{k}'
  log=out.with_suffix('.log')
  if not out.exists():
   args=[sys.executable,'-u',str(p/'replay.py'),str(results),str(out),str(seed),str(update)]
   print(time.strftime('%T'),'start',seed,'attempt',k,flush=True)
   with log.open('w') as f:
    x=subprocess.run(args,cwd=src,stdout=f,stderr=subprocess.STDOUT)
   if x.returncode!=0:
    print('error',seed,log.read_text()[-380:],flush=True)
    time.sleep(4)
    continue
  if not (out/'record.json').is_file(): continue
  s=json.loads((out/'record.json').read_text())
  if not s['match'] or s['model']!=report['sha256'] or s['update']!=update:continue
  v=Path(s['path'])
  assert v.exists() and s['sha256']==sha(v)
  meta=json.loads(subprocess.check_output(['ffprobe','-loglevel','error','-select_streams','v:0','-show_streams','-of','json',str(v)]))['streams'][0]
  assert meta['codec_name']=='h264' and meta['pix_fmt']=='yuv420p' and (meta['width'],meta['height'])==(1440,740)
  assert meta['avg_frame_rate']=='40/1' and int(meta['nb_frames'])==rs[seed]['steps']==s['frames']
  assert abs(float(meta['duration'])-s['frames']/40.)<.01
  subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-xerror','-threads','1','-i',str(v),'-f','null','-'],check=True)
  dest=output/v.name
  if not dest.exists():dest.hardlink_to(v)
  assert sha(dest)==sha(v)
  print(time.strftime('%T'),'OK',seed,v.name,s['frames'],s['delta'],s['skew'],flush=True)
  return s
 raise RuntimeError('no verified record for '+str(seed))
if __name__=='__main__':
 with (p/'film.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with ThreadPoolExecutor(max_workers=6) as ex:
   stats=list(ex.map(render,selected))
  (p/'film-results.json').write_text(json.dumps(stats,indent=2))
  print(time.strftime('%T'),'rendered all',len(stats),flush=True)

