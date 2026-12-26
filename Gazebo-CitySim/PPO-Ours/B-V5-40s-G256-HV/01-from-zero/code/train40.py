"""V5 G256 spatial multiscale 40 s from scratch, native 224x224 RGB, 90 deg FOV, 8x8 adaptive pooling."""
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
START=0
END=512
LR=1e-4
N=8
D=S/'training'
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
   assert all(0<int(v['step'])<=self.n_epochs*(UNIT//self.batch_size) for v in opt.state.values())
   assert any(not torch.equal(t.detach().cpu(),before[k]) for k,t in self.policy.state_dict().items())
   for branch in ('shallow','deep'):
    key='features_extractor.'+branch+'.0.weight'
    now=self.policy.state_dict()[key].detach().cpu()
    assert torch.isfinite(now).all() and not torch.equal(now,before[key])
    print('G_BRANCH_UPDATED',branch,(now-before[key]).abs().max().item(),flush=True)
    att='features_extractor.'+branch+'.2.conv.weight'
    updated=self.policy.state_dict()[att].detach().cpu()
    assert torch.isfinite(updated).all() and not torch.equal(updated,before[att])
    print('G_ATTENTION_UPDATED',branch,(updated-before[att]).abs().max().item(),flush=True)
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
  assert not self.model.policy.optimizer.state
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
 global before
 assert read(S/'banks.json')['banks']['train']['sha256']==META['files']['train']['sha256']
 assert read(R/'smoke/verified.json')['params']==1753549
 assert torch.cuda.is_available()
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 assert N*256==UNIT
 assert not source(512).exists() and START==0 and END==512
 D.mkdir(exist_ok=False)
 config=read(B/'train-ppo/config.json')
 config['flight'].pop('target_altitude_period_s',None)
 config['flight'].pop('target_altitude_amplitude_m',None)
 config.update(visual_encoder='SpatialMultiScaleFollowingCNN',spatial_attention=train.SPATIAL_G_CONFIG,branch_dims=[512,2048],fusion_in=2560,output=str(D),resume=None,steps=(END-START)*UNIT,seed=17,environments=N,learning_rate=LR,
  source_round=None,end_round=END,source_sha256=None,initialization='random',checkpoint_interval=16,version="CitySim V5",route_bank=str(V/'train.npz'),
  routes=read(S/'banks.json'),horizon=H,seconds=40,validation_routes=128,
  validation_split='val',validation_min_frames=MIN_FRAMES,source_world_template=str(Path(os.environ['src']).parent/'one_pillar.sdf'),
  camera_resolution=[224,224],horizontal_fov_deg=90,vertical_fov_deg=90,pool=[8,8],features_dim=256,lstm_hidden_size=256,world="CitySim urban map",num_training_routes=4096)
 import tracking_env
 config['reward']['bearing_scale_deg']=45.
 assert config['reward']==tracking_env.safe_tracking_reward_config(2.)
 assert config['stage']=='B' and not config['clearance_penalty'] and not config['transverse_clearance_shaping']
 config['reward']=tracking_env.safe_tracking_reward_config(2.,vertical_center=True)
 assert config['gamma']==train.GAMMA and config['gae_lambda']==train.GAE_LAMBDA
 assert all(Path(m.__file__).resolve().is_relative_to(R) for m in (train,tracking_env))
 assert config==read(R/'provenance/expected-config.json'), 'V5 configuration mismatch'
 emit(D/'config.json',config)
 env=SubprocVecEnv([partial(train_factory,D,i) for i in range(N)],start_method='spawn')
 try:
  env.seed(17)
  kw=dict(net_arch=dict(pi=[64],vf=[64]),log_std_init=-1.15,
          features_extractor_class=train.SpatialMultiScaleFollowingCNN,features_extractor_kwargs=dict(features_dim=256),lstm_hidden_size=256)
  model=PPO40("CnnLstmPolicy",env,n_steps=256,batch_size=64,n_epochs=5,learning_rate=LR,
              gamma=train.GAMMA,gae_lambda=train.GAE_LAMBDA,clip_range=.2,ent_coef=.005,
              target_kl=.035,policy_kwargs=kw,seed=17,device="cuda",
              tensorboard_log=str(D/'tensorboard'),verbose=0)
  assert model.num_timesteps==START*UNIT and model.n_envs==N and model.n_steps==256 and model.batch_size==64
  assert model.n_epochs==5 and model.target_kl==.035 and model.ent_coef==.005
  assert model.policy.lstm_actor.hidden_size==256 and model.policy.observation_space.shape==(3,224,224)
  opt=model.policy.optimizer
  assert isinstance(opt,torch.optim.Adam) and not opt.state and model._n_updates==0
  assert model.device.type=="cuda"
  params=sum(x.numel() for x in model.policy.parameters())
  assert params==1753549 and model.policy.features_extractor.fusion[0].in_features==2560
  net=model.policy
  enc=net.features_extractor
  assert type(enc) is train.SpatialMultiScaleFollowingCNN
  assert enc.shallow[2] is not enc.deep[2]
  for path in (enc.shallow,enc.deep):
   assert isinstance(path[2],train.SpatialAttention)
   assert path[2].conv.weight.shape==(1,2,7,7)
   assert path[3].output_size==(8,8)
  assert net.share_features_extractor and not net.shared_lstm and net.enable_critic_lstm
  assert tuple(net.features_extractor.fusion[0].weight.shape)==(256,2560)
  assert all((m.input_size,m.hidden_size,m.num_layers)==(256,256,1) for m in (net.lstm_actor,net.lstm_critic))
  assert tuple(net.action_net.weight.shape)==(4,64) and tuple(net.value_net.weight.shape)==(1,64)
  before={k:t.detach().cpu().clone() for k,t in model.policy.state_dict().items()}
  audit=dict(round=0,parent=None,initialization='random',seed=17,parameters=params,pool=[8,8],
      adam_state_entries=len(opt.state),updates=model._n_updates,learning_rate=LR,
      network='G256-SpatialMultiScaleCNN+LSTM+Actor+Critic',timesteps=model.num_timesteps,device=str(model.device))
  audit.update(features_dim=256,lstm_hidden_size=256)
  emit(D/'initialization.json',audit)
  job=read(R/'provenance/plan.json')
  assert job['run_id']==R.name and job['root']==str(R)
  job.update(initialization=audit,config_sha256=digest(D/'config.json'),code_manifest_sha256=digest(R/'logs/code.sha256'),started_at=(R/'logs/started_at').read_text().strip())
  emit(R/'RUN_ID.json',job)
  print("INITIALIZATION",audit,flush=True)
  model.learn(total_timesteps=(END-START)*UNIT,callback=Monitor40(),reset_num_timesteps=True,tb_log_name='V5-PPO')
  assert model.num_timesteps==END*UNIT
  assert checked(END)==digest(source(END))
  shutil.copyfile(source(END),D/'final.zip')
  assert digest(D/'final.zip')==checked(END)
  (D/'completed').touch()
  print("TRAIN_FINISHED",END,flush=True)
 finally:env.close()
if __name__=='__main__':main()
