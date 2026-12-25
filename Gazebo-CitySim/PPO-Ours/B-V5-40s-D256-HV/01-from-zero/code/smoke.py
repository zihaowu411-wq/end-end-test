import os, math, sys
from pathlib import Path
import train, tracking_env, quad_tracking_env, cityb
from v5ppo import *
from sb3_contrib.ppo_recurrent.policies import CnnLstmPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates

def main():
 torch.set_num_threads(1)
 assert torch.cuda.is_available()
 print('GPU',torch.cuda.get_device_name(0))
 assert source(512)==S/'round-0512.zip' and not source(512).exists()
 for m in (train,tracking_env,quad_tracking_env,cityb):
  print(m.__name__,m.__file__)
  assert Path(m.__file__).resolve().is_relative_to(R)
 prior=read(B/'train-ppo/config.json')
 assert prior['learning_rate']==1e-4 and prior['steps']==UNIT*512
 assert prior['gamma']==train.GAMMA and prior['gae_lambda']==train.GAE_LAMBDA
 assert prior['reward']['bearing_scale_deg']==35.
 prior['reward']['bearing_scale_deg']=45.
 assert prior['reward']==tracking_env.safe_tracking_reward_config(2.)
 env=CityV5PPO(R/'smoke'/'worker0','train')
 try:
  assert math.isclose(env.vertical_fov_tangent(),1.)
  obs,info=env.reset(seed=17)
  assert obs.shape==(3,224,224) and obs.dtype==np.uint8 and obs.std()>1
  print('FIRST_FRAME',obs.shape,'std',float(obs.std()),'route',env.active_id)
  pi=CnnLstmPolicy(env.observation_space,env.action_space,lambda _:1e-4,features_extractor_class=train.FollowingCNN,features_extractor_kwargs=dict(features_dim=256),lstm_hidden_size=256,net_arch=dict(pi=[64],vf=[64]),log_std_init=-1.15).to('cuda')
  params=sum(p.numel() for p in pi.parameters())
  assert params==1622081 and pi.features_extractor.network[8].in_features==2048
  assert all((m.input_size,m.hidden_size,m.num_layers)==(256,256,1) for m in (pi.lstm_actor,pi.lstm_critic))
  with torch.inference_mode():
   f=pi.features_extractor.network
   im=torch.as_tensor(obs,device='cuda').unsqueeze(0).float()/255.
   assert tuple(f[:7](im).shape)==(1,32,8,8) and tuple(f(im).shape)==(1,256)
  state=None
  for i in range(12):
   old=env.image_stamp
   a,state=pi.predict(obs,state=state,episode_start=np.array([i==0]),deterministic=True)
   obs,r,done,trunc,inf=env.step(a)
   assert obs.shape==(3,224,224) and np.isfinite(r) and env.image_stamp>old
   assert not (done or trunc)
   assert env.stage=='B' and inf['safety_factor']==1. and 'pillar_clearance_m' not in inf and 'transverse_shaping_reward' not in inf
   assert 0.<=inf['vertical_center_score']<=1.
   hor=max(0.,1.-abs(inf['bearing'])/math.radians(45))
   vert=max(0.,1.-abs(math.tan(math.radians(inf['vertical_elevation_deg']))))
   dist=math.exp(-0.5*((inf['distance']-2.)/0.95)**2)
   expected=0.3*(0.8*int(inf['valid'])+0.2*(0.4*dist+0.3*hor+0.3*vert)) if inf['visible'] else 0.
   assert math.isclose(r,expected,rel_tol=0,abs_tol=1e-10)
   if i==11:print('HV_REWARD_OK',r,inf['vertical_center_score'],inf['safety_factor'])
  data=dict(steps=12,route=int(env.active_id),split=env.split,camera=read(R/'smoke/worker0/v5-camera.json'),obs=list(obs.shape),pool=[8,8],features=256,lstm_hidden_size=256,params=params,train_updates=0,ppo_gamma=train.GAMMA,gae_lambda=train.GAE_LAMBDA,torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
  emit(R/'smoke'/'verified.json',data)
  print('SMOKE_VERIFIED',data)
 finally: env.close()
if __name__=='__main__':main()
