"""Screen checkpoints, then evaluate held-out episodes on the selected model."""
import os,sys,time,subprocess,json,hashlib,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from course_metrics import aggregate
from corridors import OPEN_REAR_STAGE, SHORT_STAGES, REAR_STAGES, new_route
from course_sight import RANGE_METRIC
import numpy as np

project=Path(__file__).resolve().parent

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run(job,stage,model,dest,seed,n,workers):
    dest.mkdir(parents=True,exist_ok=True)
    def part(args):
        s,count=args
        for i in range(4):
            folder=dest/f'batch-{s}-try{i}'
            if (folder/'evaluation.json').is_file():
                meta=json.loads((folder/'config.json').read_text())
                assert meta['stage']==stage and Path(meta['model'])==model and meta['seed']==s and meta['episodes']==count
                if stage in REAR_STAGES and meta.get('tracking_metric')!=RANGE_METRIC:
                    continue
                return folder/'trace.csv'
            if folder.exists():continue
            cmd=[sys.executable,'-u','run_course.py','evaluate','--stage',stage,'--model',str(model),
                 '--output',str(folder),'--seed',str(s),'--episodes',str(count)]
            with folder.with_suffix('.log').open('w') as log:
                proc=subprocess.run(cmd,cwd=project,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode==0 and (folder/'evaluation.json').exists():return folder/'trace.csv'
            time.sleep(4)
        raise RuntimeError('Evaluation failed: '+str(folder))
    batches=[(int(a[0]),len(a)) for a in np.array_split(np.arange(seed,seed+n),workers)]
    with ThreadPoolExecutor(workers) as pool:files=list(pool.map(part,batches))
    stats=aggregate(files,stage)
    assert sorted(x['seed'] for x in stats['episodes'])==list(range(seed,seed+n))
    stats.update(model=str(model),sha256=digest(model),files=list(map(str,files)),stage=stage)
    (dest/'summary.json').write_text(json.dumps(stats,indent=2))
    return stats['summary']

def pick(s):
    return (s['passed'],s['complete'],s['recovery_of_plan'] or 0,s['coverage'],
            -1*(s['smooth_occ'] if s['smooth_occ'] is not None else 100))

def main(job, folder='stage2'):
    if folder not in ('stage1', 'stage2'):
        raise ValueError('Expected stage1 or stage2')
    root=job/folder
    config=root/'config.json'
    while not config.exists() and (job/'status').read_text().strip()=='training':
        time.sleep(1)
    stage=json.loads(config.read_text())['stage']
    if stage not in SHORT_STAGES or (stage==OPEN_REAR_STAGE)!=(folder=='stage1'):
        raise ValueError('Checkpoint stage does not match '+folder)
    def mark(message):
        print(time.strftime('%F %T'),message,flush=True)
        (job/'eval.status').write_text(message+'\n')
    seed=38000
    for j in range(120):
        routes=[new_route(stage,np.random.default_rng(i)) for i in range(seed,seed+16)]
        h=np.histogram([np.degrees(t.yaw[0])%360 for t in routes],np.linspace(0,360,9))[0]
        if h.min()>=1 and h.max()<=4:break
        seed+=16
    print('validation seeds',seed,h,flush=True)
    screens=[]
    for n in [8,32,64,96,128,160,192,224,256]:
        model=root/f'update-{n:04}.zip'
        mark('waiting update '+str(n))
        while not model.exists():
            if (job/'status').read_text().strip()!='training':
                if model.exists():break
                raise RuntimeError('training stopped early')
            time.sleep(12)
        mark('screening update '+str(n))
        z=run(job,stage,model,job/'screen'/f'u{n:03}',seed,16,2)
        print(n,z,flush=True)
        screens.append(dict(update=n,summary=z))
    while (job/'status').read_text().strip()=='training':time.sleep(3)
    assert (job/'status').read_text().strip()=='complete'
    best=max(screens,key=lambda s:pick(s['summary']))
    selected=root/('update-%04d.zip'%best['update'])
    assert not (root/'best.zip').exists() or digest(root/'best.zip')==digest(selected)
    shutil.copy2(selected,root/'best.zip')
    (root/'selection.json').write_text(json.dumps(dict(winner=best,validation=screens,
        best_hash=digest(selected),validation_seed=seed,holdout_seed=40000),indent=2))
    mark('independent 100 on best update '+str(best['update']))
    print('selected test',run(job,stage,root/'best.zip',job/'test-best',40000,100,8),flush=True)
    mark('complete')
if __name__=='__main__':
    job=Path(sys.argv[1]).resolve()
    try:main(job, *sys.argv[2:])
    except BaseException:
        (job/'eval.status').write_text('error\n')
        raise
