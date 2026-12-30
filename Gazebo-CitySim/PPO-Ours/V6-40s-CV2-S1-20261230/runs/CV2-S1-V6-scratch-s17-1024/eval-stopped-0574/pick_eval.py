"""Frozen CV2-S1: fixed screening and separate 100-route validation."""
import sys, os, time, hashlib, json, subprocess, statistics as st
from pathlib import Path
from evaluate_s1 import routes
base=Path(__file__).resolve().parent
train=base.parent
def get(p):return json.loads(p.read_text())
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def emit(p,obj):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def model(n):return train/'models'/('round-%04d.zip'%n)
assert get(train/'config.json')['architecture']=='CV2-S1'
a=[json.loads(t) for t in (train/'iterations.jsonl').read_text().splitlines()]
e=[json.loads(t) for t in (train/'episodes.jsonl').read_text().splitlines()]
assert a[-1]['round']==574 and a[-1]['steps']==574*2048
allmodels=[]
for f in sorted((train/'models').glob('round-????.zip')):
    n=int(f.stem[6:])
    w=get(f.with_suffix('.json'))
    assert n==w['round'] and sha(f)==w['model_sha256']==a[n-1]['model_sha256']
    window=[r for r in e if (n-32)*2048<r['step']<=n*2048]
    etr=lambda rows: st.mean(v['valid_steps']/800 for v in rows)
    groups=[etr([r for r in window if r['route_mode'].startswith('building')==b]) for b in (False,True)]
    allmodels.append(dict(round=n,sha256=w['model_sha256'],episodes=len(window),
        success=st.mean(v['is_success'] for v in window),etr=etr(window),min_group_etr=min(groups)))
assert len(allmodels)==35
chosen=sorted(allmodels,key=lambda v:(-v['success'],-v['etr']))[:3]
chosen.append(max((v for v in allmodels if v not in chosen),key=lambda v:v['min_group_etr']))
if allmodels[-1] not in chosen:chosen.append(allmodels[-1])
nums=[v['round'] for v in chosen]
assert nums==[48,32,16,128,560],nums
screen,validation=[routes(k)[1] for k in ('screen','val')]
assert len(screen)==28 and len(validation)==100 and not set(screen)&set(validation)
emit(base/'candidates.json',dict(selected=nums,rule='Previous 32 rounds, top three success then ETR, best remaining minimum group ETR, last saved checkpoint. Screen success, ETR, low collision, completion, then earlier round.',checkpoints=allmodels,screen=screen,validation=validation))
log('READY',nums,'split',len(screen),len(validation))
def run(n,mode):
    dest=base/('%s-%04d'%(mode,n))
    if not (dest/'report.json').exists():
        if (mode,n)==('screen',48):
            pid=int((base/'screen-0048.pid').read_text())
            while not (dest/'report.json').exists():
                if not Path('/proc',str(pid)).exists():
                    if not (dest/'report.json').exists():raise RuntimeError('First screening worker stopped')
                    break
                time.sleep(2)
        else:
            assert not dest.exists()
            cmd=[sys.executable,'-u','evaluate_s1.py',str(model(n)),mode,str(dest),'--envs','8']
            with dest.with_suffix('.log').open('x') as f:
                proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                dest.with_suffix('.pid').write_text(str(proc.pid)+'\n')
                log('START',mode,n,proc.pid)
                if proc.wait()!=0:raise RuntimeError('See '+str(dest.with_suffix('.log')))
    r=get(dest/'report.json')
    assert r['mode']==mode and r['sha256']==sha(model(n)) and r['split']=='val'
    ids=screen if mode=='screen' else validation
    assert r['n']==len(ids) and [x['route'] for x in r['rows']]==ids
    assert sum(x['route_mode'].startswith('building') for x in r['rows'])==len(ids)//2
    log('FINISH',mode,n,r['metrics'])
    return dict(round=n,**r['metrics'])
scores=[run(n,'screen') for n in nums]
scores.sort(key=lambda r:(-r['success'],-r['etr'],r['collision'],-r['complete'],r['round']))
n=scores[0]['round']
emit(base/'selection.json',dict(selected_round=n,checkpoint=str(model(n)),sha256=sha(model(n)),scores=scores))
log('WINNER',n)
final=run(n,'val')
emit(base/'complete.json',dict(selected_round=n,metrics=final,sha256=sha(model(n)),independent_validation=100))
log('COMPLETE',final)
