"""Stress test the production shapes using repeated fixed clips, with no learning."""
from pathlib import Path
import sys,json
from collections import deque
import numpy as np
import torch as t
from no_update import SpacesOnly,DummyVecEnv,refuse,digest,create,AlgorithmS1,scene_boxes
from policy_s1 import PI_STATE


def main():
    t.set_num_threads(1)
    t.optim.Adam.step=refuse
    AlgorithmS1.train=AlgorithmS1.learn=AlgorithmS1.collect_rollouts=refuse
    data=np.load(sys.argv[1])
    rgb,uv,teacher,rew=[data[k] for k in ('rgb','uv','teach','rewards')]
    env=DummyVecEnv([SpacesOnly]*8)
    m=create(env,17)
    p=m.policy.eval()
    h0=digest(p)
    b=m.rollout_buffer
    assert b.hidden_states_pi.shape==(256,1,8,PI_STATE)
    m.ep_info_buffer=deque(maxlen=100);m.ep_success_buffer=deque(maxlen=100)
    st=m._last_lstm_states
    # Long episodes with deliberately offset resets and a 256-step buffer boundary.
    with t.no_grad():
        for k in range(256):
            j=k%16
            flags=((np.arange(8)*11+101==k)|(k==0)).astype('f')
            x=t.as_tensor(rgb[:,j],device='cuda')
            a,v,lp,nxt=p(x,st,t.as_tensor(flags,device='cuda'))
            infos=[dict(_target_only=uv[i,j],_label_only=teacher[i,j]) for i in range(8)]
            m._update_info_buffer(infos,np.zeros(8,bool))
            b.add(rgb[:,j],a.cpu().numpy(),rew[:,j],flags,v,lp,lstm_states=st)
            st=nxt
        last=p.predict_values(t.as_tensor(rgb[:,0],device='cuda'),st.vf,t.zeros(8,device='cuda'))
        assert last.shape==(8,1) and t.isfinite(last).all()
        b.compute_returns_and_advantage(last_values=last,dones=np.zeros(8,bool))
        b.label(scene_boxes())
        assert b.full and b.summary['rank_pairs']>0
        num=steps=pads=0;maximum=0.;replayed=[]
        for sample in b.get(64):
            total,pi,v,h,lp,valid,ratio,aux=m.losses(sample)
            assert t.isfinite(total) and all(t.isfinite(s) for s in aux.values())
            assert valid.sum()==64
            num+=1; steps+=int(valid.sum()); pads+=len(valid)-64
            maximum=max(maximum,float(abs(lp[valid]-sample.old_log_prob[valid]).max()))
            replayed.append(b.aligned[valid].cpu().numpy())
        assert num==32 and steps==2048 and maximum<2e-4,(steps,maximum)
        # All teacher targets must make it through the buffer exactly once.
        hashes=lambda x:sorted(row.tobytes() for row in x)
        assert hashes(np.concatenate(replayed))==hashes(b.extra)
        assert h0==digest(p) and m.num_timesteps==0 and not p.optimizer.state
        res=dict(n_frames=128,repeated_slots=steps,minibatches=num,padding=pads,
                 max_lp_error=maximum,peak_mb=t.cuda.max_memory_allocated()/2**20,
                 zero_updates=True,unchanged=h0)
    env.close()
    print('BUFFER_PASS',res)
    (Path(sys.argv[1]).parent/'buffer.json').write_text(json.dumps(res,indent=2))

if __name__=='__main__':main()
