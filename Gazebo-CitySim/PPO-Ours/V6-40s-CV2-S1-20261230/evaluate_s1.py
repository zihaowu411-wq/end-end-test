"""Deterministic RGB-only evaluation; no training or label generation.
Screen on 28 routes disjoint from 100 historical V6 validation routes.
check uses only train routes. Never expose test trajectories here.
"""
import argparse,json,time,concurrent.futures,multiprocessing
from pathlib import Path
import numpy as np
import torch
from world_s1 import WorldS1
from learning_s1 import AlgorithmS1
from train_s1 import emit,sha

def routes(mode):
    if mode=='check': return 'train',[0,16]
    with np.load('v6/routes/val.npz') as b:
        building=(b['params'][:,4]==90)
        rng=np.random.default_rng(36562)
        groups=[rng.permutation(np.flatnonzero(building==v)) for v in (0,1)]
        val,screen=[np.array([x[r] for x in groups]).T.ravel().tolist() for r in (slice(50),slice(50,None))]
        assert len(screen)==28 and len(val)==100 and not(set(val)&set(screen))
        assert sorted(val)==[0, 1, 2, 3, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 26, 27, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 43, 46, 47, 48, 49, 50, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 81, 82, 83, 84, 85, 86, 87, 89, 91, 92, 96, 98, 99, 100, 102, 103, 104, 105, 106, 109, 110, 111, 112, 113, 114, 116, 117, 119, 120, 121, 122, 123, 124, 125, 127]
        return 'val',val if mode=='val' else screen

def evaluate_one(m,e,i):
    obs,_=e.reset(seed=int(e.bank['seeds'][i]),options=dict(route_id=i))
    assert i==e.active_id
    st=None;vis=0;gap=0.;height=0.
    for k in range(800):
        a,st=m.predict(obs,state=st,episode_start=np.array([k==0]),deterministic=True)
        assert np.isfinite(a).all() and a.shape==(4,)
        obs,r,term,trunc,inf=e.step(a)
        assert '_label_only' not in inf and '_target_only' not in inf
        vis+=int(inf['visible'])
        gap+=abs(inf['distance']-2.)
        height+=abs(inf['z']-inf['target_z'])
        if term or trunc:break
    assert term or trunc
    return dict(route=i,steps=k+1,route_mode=inf['route_mode'],success=inf['is_success'],
            complete=bool(trunc and not term),etr=inf['valid_steps']/800,visible=vis/800,
            collision=bool(inf['collision']),boundary=inf['boundary'],focus_hit=inf['focus_hit'],
            gap_mae=gap/(k+1),height_mae=height/(k+1))

def block(worker,checkpoint,dest,split,ids):
    time.sleep(.7*worker)
    torch.set_num_threads(1)
    model=AlgorithmS1.load(checkpoint,device='cuda')
    rows=[]
    env=WorldS1(dest/f'sim-{worker:02d}',split,teacher=False)
    try:
        with (dest/f'routes-{worker:02d}.jsonl').open('x') as f:
            for i in ids:
                row=evaluate_one(model,env,i)
                print(json.dumps(row),flush=True);rows.append(row)
                f.write(json.dumps(row)+'\n');f.flush()
    finally:
        env.close()
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('mode',choices=['check','screen','val'])
    p.add_argument('out',type=Path)
    p.add_argument('--envs',type=int,default=8)
    args=p.parse_args()
    split,ids=routes(args.mode)
    path=args.checkpoint
    assert path.suffix=='.zip' and sha(path)==json.loads(path.with_suffix('.json').read_text())['model_sha256']
    assert json.loads((path.parent.parent/'config.json').read_text())['architecture']=='CV2-S1'
    args.out.mkdir(parents=True,exist_ok=False)
    n=min(args.envs,len(ids))
    assert 1<=n<=8
    with concurrent.futures.ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('spawn')) as pool:
        parts=[pool.submit(block,j,path,args.out,split,ids[j::n]) for j in range(n)]
        rows=[row for task in parts for row in task.result()]
    assert len(rows)==len(ids) and sorted(x['route'] for x in rows)==sorted(ids)
    rows.sort(key=lambda x:ids.index(x['route']))
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ['route','route_mode']}
    emit(args.out/'report.json',dict(mode=args.mode,sha256=sha(path),split=split,n=len(rows),metrics=summary,rows=rows))
    print('EVAL_COMPLETE',summary)
if __name__=='__main__':main()
