"""RGB-only curriculum. Run one explicitly selected stage, preserving legacy checkpoints."""
import argparse
from collections import deque
from functools import partial
import json,os,time
from pathlib import Path
import numpy as np
from run_ground import (torch, RecurrentPPO, create_environment, SubprocVecEnv,
                        GroundVehicleTracking, evaluate_model)
from stable_baselines3.common.callbacks import BaseCallback
from corridors import STAGES, altitude_for, NARROW_OPENING_M

UPDATES={'2R':256,'2N':256,'3A':192,'3B':256,'3C':320}
ENV_COUNT=8
N_STEPS=256
CNN_LR=1e-5
POLICY_LR=3e-5
BATCH=256
TRACK_MIN=.99
OUT_VIS_MIN=.96

def split_adam(model):
    # Use two rates on each optimizer step, keeping original group ordering and
    # Adam buffers for SB3 serialization and for future curriculum stages.
    opt=model.policy.optimizer
    assert isinstance(opt,torch.optim.Adam) and len(opt.param_groups)==1
    group=opt.param_groups[0]
    original=group['params']
    enc={id(p) for p in model.policy.features_extractor.parameters()}
    body=[p for p in original if id(p) not in enc]
    vision=[p for p in original if id(p) in enc]
    assert body and len(vision)==len(enc) and all(p.requires_grad for p in original)
    def before(opt,args,kwargs):
        assert len(opt.param_groups)==1 and abs(group['lr']-POLICY_LR)<1e-11
        group['params']=body
        opt.param_groups.append(dict(group,params=vision,lr=CNN_LR))
    def after(opt,args,kwargs):
        opt.param_groups.pop()
        group['params']=original
    opt.register_step_pre_hook(before)
    opt.register_step_post_hook(after)
    print('Adam CNN',sum(p.numel() for p in vision),CNN_LR,'other',sum(p.numel() for p in body),POLICY_LR,flush=True)

class Progress(BaseCallback):
    def __init__(self,path):
        super().__init__()
        self.path=path
        self.last=deque(maxlen=40)
        self.lst=np.zeros((ENV_COUNT,7))
        self.seen=0

    def _on_training_start(self):
        self.begin=time.monotonic()
        self.zero=self.model.num_timesteps

    def _on_step(self):
        for k,(row,done) in enumerate(zip(self.locals['infos'],self.locals['dones'])):
            clear=row['clear_los']
            self.lst[k]+=(clear,row['visible_los'],row['tracked_los'],row['valid'],not clear,
                          row['delta_v_mps']*(not clear),row['geometric_reward_active'])
            if done:
                o,v,g,valid,occ,change,geo=self.lst[k]
                complete=not row['failed'] and row['episode']['l']==row['episode_duration_steps']
                self.last.append((float(complete),v,g,valid/row['episode_duration_steps'],
                                  float(complete and o>0 and g/o>=TRACK_MIN and v/o>=OUT_VIS_MIN),
                                  occ,change,geo,o))
                self.seen+=1
                self.lst[k]=0
        return True

    def checkpoint(self):
        added=self.model.num_timesteps-self.zero
        if not added:return
        n=added//(ENV_COUNT*N_STEPS)
        name=self.path/f'update-{n:04}.zip'
        tmp=self.path/'saving.zip'
        self.model.save(tmp)
        os.replace(tmp,name)
        rec=dict(update=n,added=added,episodes=self.seen,fps=round(added/(time.monotonic()-self.begin),1))
        if self.last:
            c,v,t,g,p,occ,d,geo,o=np.mean(self.last,axis=0)
            rec.update(complete=c,visibility=v/o if o else None,tracking=t/o if o else None,legacy_valid=g,passed=p,
                       occ_delta=d/occ if occ else None,geometry_steps=geo)
        with (self.path/'progress.jsonl').open('a') as f:
            print(json.dumps(rec),file=f)
        print('COURSE',json.dumps(rec),flush=True)

    def _on_rollout_start(self):self.checkpoint()
    def _on_training_end(self):self.checkpoint()

def train(a):
    env=SubprocVecEnv([partial(create_environment,a.output/f'sim-{i}',a.stage)
                        for i in range(ENV_COUNT)],start_method='spawn')
    try:
        m=RecurrentPPO.load(a.model,env=env,seed=a.seed,device='cuda',n_steps=N_STEPS,
                            learning_rate=POLICY_LR,batch_size=BATCH)
        assert m.device.type=='cuda' and m.n_epochs==5 and m.policy.share_features_extractor
        assert m.observation_space.shape==(3,144,256) and m.action_space.shape==(2,)
        split_adam(m)
        print('from',m.num_timesteps,'steps',m.device,m.observation_space,m.action_space,flush=True)
        m.learn(a.updates*N_STEPS*ENV_COUNT,reset_num_timesteps=False,callback=Progress(a.output))
        m.save(a.output/'final.zip')
    finally:env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','evaluate'])
    parser.add_argument('--stage',choices=STAGES,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--updates',type=int)
    a=parser.parse_args()
    if not a.model.is_file():parser.error('checkpoint missing')
    a.updates=a.updates or UPDATES[a.stage]
    a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    config=dict(vars(a),altitude_m=altitude_for(a.stage),
                opening_m=NARROW_OPENING_M if a.stage=='2N' else 2.44,
                policy_lr=POLICY_LR,cnn_lr=CNN_LR,batch=BATCH,envs=ENV_COUNT,n_steps=N_STEPS,
                track_min=TRACK_MIN,visibility_min=OUT_VIS_MIN,device='cuda' if a.mode=='train' else 'cpu')
    (a.output/'config.json').write_text(json.dumps(config,default=str,indent=2))
    torch.set_num_threads(2 if a.mode=='train' else 1)
    torch.set_num_interop_threads(1)
    if a.mode=='train':train(a)
    else:
        evaluate_model(a)
        from course_metrics import aggregate
        report=aggregate([a.output/'trace.csv'], a.stage)
        (a.output/'summary.json').write_text(json.dumps(report,indent=2))
        print('Line of sight metrics',report['summary'])
