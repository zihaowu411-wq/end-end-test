"""8 isolated Gazebo workers. Fixed V6 reference commands only."""
from pathlib import Path
import json,time
import numpy as np
from design import route,actions
from policy_s1 import OFFSETS
from world_s1 import training_env,scene_boxes
from geometry_s1 import generate_labels


def choose(bank):
    modes=bank['mode']
    selected=[]
    for mode in sorted(set(modes)):
        choices=[]
        for i in np.flatnonzero(modes==mode)[:8]:
            pars=bank['params'][i]
            t,p,_=route(int(pars[0]),*pars[1:])
            assert np.allclose(t,bank['poses'][i])
            cmd=actions(p).astype('f')
            start,end=bank['window'][i]
            ix=np.arange(max(12,start-65),min(760,end+75))
            state=np.column_stack((p[ix],np.full(len(ix),20),t[ix[:,None]+np.arange(1,21)].reshape(-1,80)))
            cand=np.tile(np.asarray(OFFSETS,'f')[None]*.4,(len(ix),1,1))
            y,_=generate_labels(state,cand,scene_boxes())
            count=np.abs(y[:,1::2,:2]-y[:,2::2,:2]).sum((1,2))
            peaks=np.convolve(count,np.ones(16),'valid')
            k=int(ix[np.argmax(peaks)])
            choices.append((int(peaks.max()),int(i),k,cmd))
        choices.sort(key=lambda x:-x[0])
        selected.extend(choices[:2 if mode.startswith('building') else 1])
    assert len(selected)==8
    return selected


def main():
    work=Path('checks')/f'eight-{time.time_ns()}'
    work.mkdir()
    with np.load('v6/routes/train.npz') as bank:
        spec=choose(bank)
        ids=[v[1] for v in spec]
        print('scripted case selection',[(i,bank['mode'][i],k,n) for n,i,k,_ in spec],flush=True)
    env=training_env(work,8)
    saved={k:[] for k in range(8)}
    try:
        env.seed(241)
        env.set_options([{'route_id':i} for i in ids])
        obs=env.reset()
        assert env.get_attr('active_id')==ids
        starts=[v[2] for v in spec]
        for k in range(max(starts)+16):
            act=np.stack([v[3][k] for v in spec])
            x,rew,done,info=env.step(act)
            assert not done.any()
            for n,item in enumerate(info):
                if starts[n]<=k<starts[n]+16:
                    assert item['route_id']==ids[n]
                    saved[n].append((obs[n].copy(),item['_target_only'],item['_label_only'],rew[n]))
            obs=x
    finally:
        env.close()
    rgb,uv,teach,rewards=[np.stack([[step[key] for step in saved[n]] for n in range(8)]) for key in range(4)]
    assert rgb.shape==(8,16,3,224,224) and uv.shape==(8,16,3)
    assert np.isfinite(teach).all()
    np.savez(work/'frames.npz',rgb=rgb,uv=uv,teach=teach,rewards=rewards,ids=ids,starts=starts)
    print('FRAMES_PASS',work,list(rgb.shape),flush=True)
if __name__=='__main__':main()
