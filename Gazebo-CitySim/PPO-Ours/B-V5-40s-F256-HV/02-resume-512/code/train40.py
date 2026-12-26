"""V5 F256 multi-scale 40 s continuation from round 512, native 224x224 RGB, 90 deg FOV, 8x8 adaptive pooling."""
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
END=1024
LR=1e-4
N=8
D=S/'training'
PARENT_HASH='71805196e18016a824e05812f7f3d060b48064f37f36eb4d2d4c32dea069a46a'
SAMPLERS=read(R/'parent/routes_resume.json')
def resumed_factory(dest,i):
 e=train_factory(dest,i)
 assert SAMPLERS[i]['valid'] and SAMPLERS[i]['worker']==i
 e.unwrapped.np_random.bit_generator.state=SAMPLERS[i]['state']
 return e
class PPO40(RecurrentPPO):
 def train(self):
  super().train()
  assert self.num_timesteps%UNIT==0
  n=self.num_timesteps//UNIT
  opt=self.policy.optimizer
  assert opt.param_groups[0]['lr']==LR and len(opt.state)>0
  rec=dict(round=n,steps=self.num_timesteps,transfer_steps=self.num_timesteps-START*UNIT,
      updates=self._n_updates,time=time.time(),elapsed=round(monotonic()-self.start_clock,3),
      fps=round((n-START)*UNIT/(monotonic()-self.start_clock),2),lr=opt.param_groups[0]['lr'])
  if n==START+1:
   assert all(old_step<int(v['step'])<=old_step+self.n_epochs*(UNIT//self.batch_size) for v in opt.state.values())
   assert any(not torch.equal(t.detach().cpu(),before[k]) for k,t in self.policy.state_dict().items())
   for branch in ('shallow','deep'):
    key='features_extractor.'+branch+'.0.weight'
    now=self.policy.state_dict()[key].detach().cpu()
    assert torch.isfinite(now).all()
    print('F_BRANCH_UPDATE',branch,(now-before[key]).abs().max().item(),flush=True)
   print('FIRST_UPDATE_VERIFIED',max(int(v['step']) for v in opt.state.values()),flush=True)
   assert torch.isfinite(self.policy.features_extractor.fusion[0].weight).all()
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
  assert self.model._last_obs.shape==(N,3,224,224)
  assert self.model.policy.optimizer.state and self.model._total_timesteps==END*UNIT
  assert list(e.get_attr('active_id'))==[st['next_id'] for st in SAMPLERS]
  assert np.all(self.model._last_episode_starts)
  emit(D/'started.json',dict(start_round=START,target_round=END,total_timesteps=self.model._total_timesteps,
      initial_timesteps=self.num_timesteps,observation_shape=list(self.model._last_obs.shape),
      worker_routes=[int(i) for i in e.get_attr('active_id')],optimizer_step=old_step,at=time.time()))
  assert all(a.std()>1 for a in self.model._last_obs)
  assert all(abs(v-1.)<1e-6 for v in e.env_method('vertical_fov_tangent'))
  print('START V5 8 x 800 TRAIN' ,e.get_attr('route_key'),e.get_attr('route_label'),flush=True)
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
 global before,old_step
 assert read(S/'banks.json')['banks']['train']['sha256']==META['files']['train']['sha256']
 assert checked(START)==PARENT_HASH and read(R/'parent/RUN_ID.json')['initialization']['parameters']==1753353
 assert torch.cuda.is_available()
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 assert N*256==UNIT
 assert not source(END).exists() and END-START==512
 D.mkdir(exist_ok=False)
 config=read(R/'parent/config.json')
 assert digest(R/'parent/config.json')==read(R/'parent/RUN_ID.json')['config_sha256']
 assert read(S/'banks.json')==read(R/'parent/banks.json')
 config.update(output=str(D),resume=str(source(START)),steps=(END-START)*UNIT,
     source_round=START,end_round=END,source_sha256=PARENT_HASH,initialization='resume',optimizer_reset=False,
     source_world_template=str(Path(os.environ['src']).parent/'one_pillar.sdf'),route_bank=str(V/'train.npz'),
     cumulative_steps=END*UNIT,validation_routes=128)
 config['routes']['parent_sha256']=PARENT_HASH
 import tracking_env
 assert config['reward']['bearing_scale_deg']==45.
 assert config['reward']==tracking_env.safe_tracking_reward_config(2.,vertical_center=True)
 assert config['gamma']==train.GAMMA and config['gae_lambda']==train.GAE_LAMBDA
 assert all(Path(m.__file__).resolve().is_relative_to(R) for m in (train,tracking_env))
 assert config==read(R/'provenance/expected-config.json')
 assert config['stage']=='B' and not config['transverse_clearance_shaping'] and not config['clearance_penalty']
 emit(D/'config.json',config)
 env=SubprocVecEnv([partial(resumed_factory,D,i) for i in range(N)],start_method='spawn')
 try:
  model=PPO40.load(source(START),env=env,device='cuda',force_reset=True,
                   tensorboard_log=str(D/'tensorboard'),verbose=0)
  # Keep the verified state of each worker's route RNG, not the initial seed.
  env._reset_seeds()
  for pair in model._last_lstm_states:
   for tensor in pair:tensor.zero_()
  assert model.seed==17 and model.learning_rate==LR and model.gamma==config['gamma']
  assert model.gae_lambda==config['gae_lambda'] and model.clip_range(1.)==config['clip_range']
  assert model._n_updates==read(source(START).with_suffix('.json'))['updates']
  assert model.num_timesteps==START*UNIT and model.n_envs==N and model.n_steps==256 and model.batch_size==64
  assert model.n_epochs==5 and model.target_kl==.035 and model.ent_coef==.005
  assert model.policy.lstm_actor.hidden_size==256 and model.policy.observation_space.shape==(3,224,224)
  opt=model.policy.optimizer
  assert isinstance(opt,torch.optim.Adam) and opt.state and opt.param_groups[0]['lr']==LR
  assert model.device.type=="cuda"
  params=sum(x.numel() for x in model.policy.parameters())
  assert params==1753353 and model.policy.features_extractor.fusion[0].in_features==2560
  net=model.policy
  assert type(net.features_extractor) is train.MultiScaleFollowingCNN
  assert net.features_extractor.shallow[2].output_size==net.features_extractor.deep[2].output_size==(8,8)
  assert net.share_features_extractor and not net.shared_lstm and net.enable_critic_lstm
  assert tuple(net.features_extractor.fusion[0].weight.shape)==(256,2560)
  assert all((m.input_size,m.hidden_size,m.num_layers)==(256,256,1) for m in (net.lstm_actor,net.lstm_critic))
  assert tuple(net.action_net.weight.shape)==(4,64) and tuple(net.value_net.weight.shape)==(1,64)
  before={k:t.detach().cpu().clone() for k,t in model.policy.state_dict().items()}
  with zipfile.ZipFile(source(START)) as z:
   weights=torch.load(io.BytesIO(z.read('policy.pth')),weights_only=True,map_location='cpu')
   prevopt=torch.load(io.BytesIO(z.read('policy.optimizer.pth')),weights_only=True,map_location='cpu')
  assert weights.keys()==before.keys() and all(torch.equal(weights[k],before[k]) for k in weights)
  now=opt.state_dict()
  assert now['param_groups']==prevopt['param_groups']
  assert now['state'].keys()==prevopt['state'].keys()
  for k,prev in prevopt['state'].items():
   assert prev.keys()==now['state'][k].keys()
   assert all(torch.equal(t,now['state'][k][j].detach().cpu()) for j,t in prev.items())
  old_step=max(int(v['step']) for v in opt.state.values())
  assert old_step==77598 and all(int(x['step'])==old_step for x in opt.state.values())
  audit=dict(round=START,parent=PARENT_HASH,initialization='resume',seed=17,parameters=params,pool=[8,8],
      restored_weights=True,restored_adam=True,adam_step=old_step,optimizer_reset=False,
      adam_state_entries=len(opt.state),updates=model._n_updates,learning_rate=LR,
      network='F256-MultiScaleCNN+LSTM+Actor+Critic',timesteps=model.num_timesteps,device=str(model.device))
  audit.update(features_dim=256,lstm_hidden_size=256)
  emit(D/'initialization.json',audit)
  job=read(R/'provenance/plan.json')
  assert job['root']==str(R) and job['run_id']==R.name and job['parent_sha256']==PARENT_HASH
  job.update(initialization=audit,config_sha256=digest(D/'config.json'),code_manifest_sha256=digest(R/'logs/code.sha256'),started_at=(R/'logs/started_at').read_text().strip())
  emit(R/'RUN_ID.json',job)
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
