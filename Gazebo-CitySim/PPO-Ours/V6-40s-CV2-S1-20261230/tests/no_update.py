"""Exercise S1 on fixed RGB clips, with optimizer and interaction disabled."""
from pathlib import Path
from collections import deque
import io,hashlib,json,sys
import torch as t,numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.distributions import DiagGaussianDistribution
from train_s1 import create
from learning_s1 import AlgorithmS1,BufferS1
from world_s1 import scene_boxes
from policy_s1 import PI_STATE
from auxiliary_s1 import supervised_losses
from evaluate_s1 import routes


class SpacesOnly(gym.Env):
    action_space=gym.spaces.Box(-1.,1.,(4,),dtype=np.float32)
    observation_space=gym.spaces.Box(0,255,(3,224,224),dtype=np.uint8)
    def step(self,a):raise AssertionError('no policy interaction')
    def reset(self,**kwargs):raise AssertionError('no simulated policy rollouts')


def refuse(*args,**kwargs):
    raise AssertionError('no training in this probe')


def digest(p):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in p.parameters())).hexdigest()


def check_gradients(model,sample):
    p=model.policy
    with t.backends.cudnn.flags(enabled=False):
        total,actor,value,entropy,lp,valid,ratio,aux=model.losses(sample)
        assert t.isfinite(total) and valid.any()
        assert (ratio.detach()[valid]-1.).abs().max()<2e-4
        # Verify padding cannot affect targets or direct auxiliary gradients.
        orig=model.rollout_buffer.aligned
        masked=orig.clone()
        masked[~valid]=0
        alt=supervised_losses(p,masked,valid)
        assert all(t.allclose(aux[k],alt[k]) for k in aux)
        paths={'position':p.target.heat,'visibility':p.target.visibility,
               'collision':p.reader.outcome[-1],'tracking':p.reader.outcome[-1],
               'ranking':p.reader.query[0]}
        sizes={}
        for key,head in paths.items():
            g=t.autograd.grad(aux[key],head.weight,retain_graph=True)[0]
            assert t.isfinite(g).all()
            sizes[key]=float(g.norm())
        grads=t.autograd.grad(total,tuple(p.parameters()),allow_unused=True)
        norm={k:float(g.norm()) for (k,_),g in zip(p.named_parameters(),grads) if g is not None}
        assert np.isfinite(list(norm.values())).all()
        # Gate gradients may be exactly zero: inherited zero-initialized correction.
        for name in ('features_extractor.stem','lstm_actor','lstm_critic','action_net','value_net',
                     'memory.input_gates','memory.state_gates','reader.attn','target.heat','target.visibility','delta'):
            assert any(x>0 for key,x in norm.items() if key.startswith(name+'.')),name
        return float((lp[valid]-sample.old_log_prob[valid]).detach().abs().max()),sizes


def main():
    t.set_num_threads(1)
    t.optim.Adam.step=refuse
    AlgorithmS1.train=AlgorithmS1.learn=AlgorithmS1.collect_rollouts=refuse
    np.random.seed(17);t.manual_seed(17)
    data=np.load(sys.argv[1]);rgb,uv,teacher,rew=[data[k] for k in ('rgb','uv','teach','rewards')]
    env=DummyVecEnv([SpacesOnly]*8)
    m=create(env,17)
    p=m.policy.eval()
    initial=digest(p)
    assert m.n_steps==256 and m.batch_size==64 and m.n_envs==8
    assert not p.optimizer.state and m.num_timesteps==0
    assert set(id(w) for w in p.parameters())==set(id(w) for g in p.optimizer.param_groups for w in g['params'])
    assert isinstance(p.action_dist,DiagGaussianDistribution)
    assert len(set(routes('val')[1])&set(routes('screen')[1]))==0
    b=BufferS1(16,m.observation_space,m.action_space,(16,1,8,256),'cuda',gamma=m.gamma,gae_lambda=m.gae_lambda,n_envs=8)
    m.rollout_buffer=b
    m.ep_info_buffer=deque(maxlen=100);m.ep_success_buffer=deque(maxlen=100)
    st=m._last_lstm_states
    assert st.pi[0].shape==(1,8,PI_STATE) and st.vf[0].shape==(1,8,256)
    sizes={}; maxerr=0.;coverage=0;padded=0
    tf=lambda a:t.as_tensor(a,device='cuda')
    starts=np.zeros((8,16),'f'); starts[:,0]=1.; starts[0,6]=1.;starts[3,11]=1.
    with t.no_grad():
        for k in range(16):
            x=tf(rgb[:,k]);start=tf(starts[:,k])
            a,v,lp,nxt=p(x,st,start)
            sampled=p.collected.cpu().numpy().copy()
            assert np.isfinite(sampled).all() and sampled.shape==(8,9,4)
            infos=[dict(_target_only=uv[i,k],_label_only=teacher[i,k]) for i in range(8)]
            m._update_info_buffer(infos,np.zeros(8,bool))
            assert all(not d for d in infos)
            b.add(rgb[:,k],a.cpu().numpy(),rew[:,k],starts[:,k],v,lp,lstm_states=st)
            assert np.array_equal(b.candidates[k],sampled)
            assert np.array_equal(b.uv[k],uv[:,k])
            if k==6:
                pred,state=m.predict(rgb[0,k],deterministic=True)
                assert np.max(np.abs(pred-sampled[0,0]))<2.e-5
                assert np.max(np.abs(state[0][0,0]-nxt.pi[0][0,0].cpu().numpy()))<5e-5
            st=nxt
        b.label(scene_boxes())
        assert b.summary['rank_pairs']>0
        assert np.array_equal(b.rewards,rew.T.astype(b.rewards.dtype))
        assert np.max(abs(b.rewards-rew.T))<2e-8
        # For loss wiring only, no update. These are not on-policy returns.
        b.compute_returns_and_advantage(last_values=t.zeros(8,device='cuda'),dones=np.ones(8,bool))
        seq=tf(rgb.reshape(-1,3,224,224));reset=tf(starts.reshape(-1))
        dist,s,_,ctx,cand,gate,inc=p.branches(seq,m._last_lstm_states.pi,reset)
        assert inc.abs().max()==0
        assert ctx[1].shape==(128,64,13,13) and ctx[4].shape==(128,676)
        assert t.allclose(s[0],st.pi[0],atol=6.e-5)
        ht,maps=ctx[:2]
        raw,z,w=p.reader(ht,maps,cand,inspect=True)
        assert w.shape==(128,4,9,169) and z.shape==(128,9,64) and raw.shape==(128,9,4)
        assert t.allclose(w.sum(-1),t.ones_like(w[...,0]),atol=1.e-5)
        perm=t.tensor([2,1,0,4,3,6,5,8,7],device='cuda')
        shuffled=p.reader(ht,maps,cand[:,perm])[0]
        assert t.allclose(shuffled,raw[:,perm],atol=1.e-5)
        spatial_delta=float((p.reader(ht,maps.roll(32,0),cand)[0]-raw).abs().mean())
        action_delta=float((w[:,:,1]-w[:,:,2]).abs().max())
        assert spatial_delta>0 and action_delta>0
        assert np.max(abs(cand.cpu().numpy()-b.candidates.transpose(1,0,2,3).reshape(-1,9,4)))<2e-5
    for sample in b.get(64):
        mask=sample.mask>0; valid=int(mask.sum())
        coverage+=valid;padded+=len(mask)-valid
        # Verify label and candidate shuffling using exact RGB frame matching.
        keys={hashlib.sha256(rgb[i,j].tobytes()).digest():(i,j) for i in range(8) for j in range(16)}
        assert len(keys)==128
        for x,aux in zip(sample.observations[mask].cpu().numpy(),b.aligned[mask].cpu().numpy()):
            i,j=keys[hashlib.sha256(x.astype(np.uint8).tobytes()).digest()]
            assert np.array_equal(aux[:36],b.candidates[j,i].reshape(-1))
            assert np.array_equal(aux[74:77],uv[i,j])
        e,g=check_gradients(m,sample)
        maxerr=max(e,maxerr)
        for k,v in g.items():sizes[k]=max(sizes.get(k,0.),v)
    assert coverage==128 and padded>0 and min(sizes.values())>0
    assert all(u.grad is None for u in p.parameters())
    assert not p.optimizer.state and initial==digest(p) and m.num_timesteps==0
    test=rgb[0,0]
    a,_=m.predict(test,deterministic=True)
    mem=io.BytesIO();m.save(mem);mem.seek(0)
    back=AlgorithmS1.load(mem,device='cuda')
    aa,_=back.predict(test,deterministic=True)
    assert np.array_equal(a,aa) and digest(back.policy)==initial
    assert not back.policy.optimizer.state and back.num_timesteps==0
    result=dict(params=sum(v.numel() for v in p.parameters()),input=list(rgb.shape),coverage=coverage,
        padded=padded,log_prob_error=maxerr,grad_norm=sizes,attention=list(w.shape),
        swap_effect=spatial_delta,query_effect=action_delta,buffer=b.summary,
        before=initial,after=digest(p),optimizer_steps=0,model_steps=m.num_timesteps,reload=True)
    print('MODEL_PASS',result)
    path=Path(sys.argv[1]).parent/'validation.json'
    path.write_text(json.dumps(result,allow_nan=False,indent=2))
    env.close()
if __name__=='__main__':main()
