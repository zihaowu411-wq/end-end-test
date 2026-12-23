"""Stage B V5: transfer all policy and value weights; clear Adam moments and counters."""
from pathlib import Path
from functools import partial
from time import monotonic
from collections import deque
import time,sys,json,hashlib,zipfile,os,shutil,io
import numpy as np
import torch
import train
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from v5ppo import B,R,S,V,UNIT,H,MIN_FRAMES,META,RecurrentPPO,train_factory,source,read,emit,digest,checked
START=512
END=640
LR=1e-4
N=8
D=S/'transfer'
class PPO40(RecurrentPPO):
 def train(self):
  super().train()
  assert self.num_timesteps%UNIT==0
  n=self.num_timesteps//UNIT
  opt=self.policy.optimizer
  assert opt.param_groups[0]['lr']==LR and len(opt.state)>0
  rec=dict(round=n,transfer_round=n-START,steps=self.num_timesteps,transfer_steps=self.num_timesteps-START*UNIT,
      updates=self._n_updates,time=time.time(),elapsed=round(monotonic()-self.start_clock,3),
      fps=round((n-START)*UNIT/(monotonic()-self.start_clock),2),lr=opt.param_groups[0]['lr'])
  if n==START+1:
   assert all(0<int(v['step'])<=self.n_epochs*(UNIT//self.batch_size) for v in opt.state.values())
   assert any(not torch.equal(t.detach().cpu(),before[k]) for k,t in self.policy.state_dict().items())
   print('FIRST_UPDATE_VERIFIED',max(int(v['step']) for v in opt.state.values()),flush=True)
  if n%16==0 or n==END:
   assert all(torch.isfinite(t).all() for t in self.policy.parameters())
   p=source(n)
   tmp=p.with_name(p.stem+'.writing.zip')
   assert not p.exists()
   self.save(tmp,exclude=['start_clock'])
   with zipfile.ZipFile(tmp) as z:assert z.testzip() is None and json.loads(z.read('data'))['num_timesteps']==self.num_timesteps
   tmp.replace(p)
   rec['sha256']=digest(p)
   emit(p.with_suffix('.json'),rec)
  emit(D/'status.json',rec)
  with (D/'iterations.jsonl').open('a') as f:print(json.dumps(rec),file=f)
  print('V5 POST UPDATE',json.dumps(rec),flush=True)
class Monitor40(BaseCallback):
 def _on_training_start(self):
  e=self.training_env
  assert self.num_timesteps==START*UNIT and e.num_envs==N
  assert e.get_attr('duration')==[H]*N and e.get_attr('split')==['train']*N
  assert e.get_attr('bank_sha256')==[META['files']['train']['sha256']]*N
  assert self.model._last_obs.shape==(N,3,144,256)
  assert not self.model.policy.optimizer.state
  print('START V5 8 x 800 TRAIN',e.get_attr('route_key'),e.get_attr('route_label'),flush=True)
  self.model.start_clock=monotonic()
  self.valid=np.zeros(N,int);self.visible=np.zeros(N,int);self.count=0
 def _on_step(self):
  for i,(done,info) in enumerate(zip(self.locals['dones'],self.locals['infos'])):
   assert info['episode_duration_steps']==H
   self.valid[i]+=int(info['valid']);self.visible[i]+=int(info['visible'])
   if done:
    l=int(info['episode']['l'])
    assert 0<l<=H
    r=dict(worker=i,training_step=self.num_timesteps,steps=l,route_id=info['route_id'],seed=info['route_seed'],
           mode=info['route_mode'],collision=bool(info['collision']),valid=int(self.valid[i]),visible=int(self.visible[i]),
           reward=float(info['episode']['r']))
    with (D/'episodes.jsonl').open('a') as f:print(json.dumps(r),file=f)
    self.count+=1
    self.valid[i]=0;self.visible[i]=0
  if self.num_timesteps%1024==0:
   print('COLLECT',self.num_timesteps,'episodes',self.count,flush=True)
  return True
def main():
 global before
 assert read(S/'banks.json')['banks']['train']['sha256']==META['files']['train']['sha256']
 assert any(read(p)['steps']==H for p in (S/'val-0512').glob('episode-*.json'))
 assert torch.cuda.is_available()
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 assert N*256==UNIT
 origin=source(START);sha=checked(START)
 D.mkdir(exist_ok=False)
 config=read(B/'train-ppo/config.json')
 config['flight'].pop('target_altitude_period_s',None)
 config['flight'].pop('target_altitude_amplitude_m',None)
 config.update(output=str(D),resume=str(origin),steps=(END-START)*UNIT,seed=17,environments=N,learning_rate=LR,
  source_round=START,end_round=END,source_sha256=sha,optimizer_reset=True,version="CitySim V5",route_bank=str(V/'train.npz'),
  routes=read(S/'banks.json'),horizon=H,seconds=40,validation_rounds=list(range(START,END+1,32)),
  validation_split='val',validation_min_frames=MIN_FRAMES,source_world_template=str(Path(os.environ['src']).parent/'one_pillar.sdf'),
  camera_resolution=[256,144],horizontal_fov_deg=70,world="CitySim urban map",num_training_routes=4096)
 emit(D/'config.json',config)
 with zipfile.ZipFile(origin) as z:
  before=torch.load(io.BytesIO(z.read("policy.pth")),map_location='cpu',weights_only=True)
 env=SubprocVecEnv([partial(train_factory,D,i) for i in range(N)],start_method='spawn')
 try:
  env.seed(17)
  model=PPO40.load(origin,env=env,device='cuda',force_reset=True,seed=17,n_steps=256,learning_rate=LR,
                tensorboard_log=str(D/'tensorboard'),verbose=0)
  assert model.num_timesteps==START*UNIT and model.n_envs==N and model.n_steps==256 and model.batch_size==64
  assert model.n_epochs==5 and model.target_kl==.035 and model.ent_coef==.005
  assert model.policy.lstm_actor.hidden_size==96 and model.policy.observation_space.shape==(3,144,256)
  opt=model.policy.optimizer
  assert isinstance(opt,torch.optim.Adam) and opt.state
  initial_max=max(int(v['step']) for v in opt.state.values())
  assert initial_max>0
  opt.state.clear()
  opt.zero_grad(set_to_none=True)
  for param_group in opt.param_groups:param_group['lr']=LR
  assert not opt.state
  for k in ('ep_info_buffer','ep_success_buffer'):setattr(model,k,None)
  for pair in model._last_lstm_states:
   for tensor in pair:tensor.zero_()
  state=model.policy.state_dict()
  assert before.keys()==state.keys() and all(torch.equal(before[k],t.detach().cpu()) for k,t in state.items())
  audit=dict(round=START,parent=sha,policy_tensors_identical=len(state),old_adam_max_step=initial_max,
      adam_state_entries=len(opt.state),updates=model._n_updates,learning_rate=LR,network='CNN+LSTM+Actor+Critic',timesteps=model.num_timesteps)
  emit(D/'initialization.json',audit)
  print("INITIALIZATION",audit,flush=True)
  model.learn(total_timesteps=(END-START)*UNIT,callback=Monitor40(),reset_num_timesteps=False,tb_log_name='V5-PPO')
  assert model.num_timesteps==END*UNIT
  assert checked(END)==digest(source(END))
  shutil.copyfile(source(END),D/'final.zip')
  assert digest(D/'final.zip')==checked(END)
  (D/'completed').touch()
  print("TRAIN_FINISHED",END,flush=True)
 finally:env.close()
if __name__=='__main__':main()
