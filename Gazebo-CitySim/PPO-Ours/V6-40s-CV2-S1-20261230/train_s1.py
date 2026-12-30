"""Run from the experiment root after sourcing setup.sh. New random runs only."""
import argparse,time,json,hashlib
from pathlib import Path
import numpy as np
import torch as th
from learning_s1 import AlgorithmS1,PolicyS1,Visual
from world_s1 import training_env
from stable_baselines3.common.callbacks import BaseCallback

def emit(file,data):
    path=Path(file);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def create(env,seed,*,n_steps=256):
    return AlgorithmS1(PolicyS1,env,seed=seed,device='cuda',learning_rate=1e-4,n_steps=n_steps,
        n_epochs=5,batch_size=64,gamma=.99**.3,gae_lambda=.95**.3,clip_range=.2,
        ent_coef=.005,vf_coef=.5,max_grad_norm=.5,target_kl=.035,verbose=0,
        policy_kwargs=dict(net_arch=dict(pi=[64],vf=[64]),log_std_init=-1.15,
            features_extractor_class=Visual,lstm_hidden_size=256,enable_critic_lstm=True,shared_lstm=False))

class Episodes(BaseCallback):
    def __init__(self,dest):
        super().__init__();self.dest=dest
        self.count=0;self.wins=0
    def _on_step(self):
        for i,d in enumerate(self.locals['infos']):
            if 'episode' in d:
                rec=dict(d['episode'],step=self.num_timesteps,worker=i)
                with (self.dest/'episodes.jsonl').open('a') as f:f.write(json.dumps(rec,default=float)+'\n')
                self.count+=1;self.wins+=int(rec['is_success'])
        return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['train'])
    p.add_argument('--name',required=True)
    p.add_argument('--rounds',type=int,required=True)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--envs',type=int,default=8)
    a=p.parse_args()
    assert 0<a.envs<=8 and a.rounds>0
    assert a.name.replace('-','').replace('_','').isalnum()
    assert th.cuda.is_available()
    th.set_num_threads(1)
    assert Path.cwd().resolve()==Path(__file__).resolve().parent
    d=Path('runs')/a.name
    d.mkdir(parents=True,exist_ok=False)
    (d/'models').mkdir()
    begin=time.time()
    unit=256*a.envs
    print('starting',a,flush=True)
    env=training_env(d,a.envs)
    try:
        model=create(env,a.seed)
        net=model.policy
        assert model.num_timesteps==0 and not net.optimizer.state
        assert np.prod(model.observation_space.shape)==3*224**2
        uid=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()
        meta=dict(args=vars(a),device=th.cuda.get_device_name(),init='independent_random',parent=None,
          initial_parameter_sha256=uid,parameters=sum(v.numel() for v in net.parameters()),steps_per_round=unit,
          architecture='CV2-S1',stage='CitySim V6/train',shape=[3,224,224],hfov=90,horizon=800,hz=20,
          reward='V5-HV',safety_factor=1.,transverse=False,collision=-5,
          n_epochs=5,batch_size=64,lr=1e-4,ent_coef=.005,clip=.2,gamma=model.gamma,gae_lambda=model.gae_lambda,
          target_kl=model.target_kl,aux_weights=model.aux_weights,offsets=net.offsets.tolist(),
          TF32=th.backends.cudnn.allow_tf32,
          seed_policy='new random parameters and new Adam, no warm start',
          versions={k:__import__('importlib.metadata',fromlist=['version']).version(k) for k in ['torch','sb3-contrib','stable-baselines3','gymnasium']},
          files={f:sha(f) for f in ['city_c.py','kinematics.cpp','kinematics.so','policy_s1.py','learning_s1.py','auxiliary_s1.py','world_s1.py','geometry_s1.py','train_s1.py','environment.sha256','setup.sh','v6/routes/train.npz','v6/frozen224.py']})
        emit(d/'config.json',meta)
        print('initialization',uid,'params',meta['parameters'],'startup',time.time()-begin)
        cb=Episodes(d)
        start=time.monotonic();last=start
        def report(m):
            nonlocal last
            nr=m.num_timesteps//unit
            s=dict(m.rollout_buffer.summary)
            s.update({k:float(v) for k,v in m.logger.name_to_value.items() if k.startswith('train/') and np.isfinite(v)})
            s.update(round=nr,steps=m.num_timesteps,wall_s=time.monotonic()-last,elapsed_s=time.monotonic()-start,
                episodes=cb.count,wins=cb.wins,peak_alloc_mb=round(th.cuda.max_memory_allocated()/2**20))
            if nr%16==0 or nr==a.rounds:
                z=d/'models'/f'round-{nr:04d}.zip'
                tmp=z.with_suffix('.partial.zip')
                m.save(tmp);tmp.replace(z)
                s['model_sha256']=sha(z)
                emit(z.with_suffix('.json'),s)
            s['total_s']=time.monotonic()-last
            last=time.monotonic()
            with (d/'iterations.jsonl').open('a') as f:f.write(json.dumps(s,allow_nan=False)+'\n')
            print(json.dumps(s,allow_nan=False),flush=True)
        model.after_update=report
        model.learn(total_timesteps=unit*a.rounds,callback=cb,log_interval=1)
        assert model.num_timesteps==unit*a.rounds
        result=dict(steps=model.num_timesteps,rounds=a.rounds,seconds=time.monotonic()-start,
           episodes=cb.count,stats='complete',final='round-%04d.zip'%a.rounds)
        emit(d/'complete.json',result)
        print('COMPLETE',result)
    finally:
        env.close()

if __name__=='__main__':main()
