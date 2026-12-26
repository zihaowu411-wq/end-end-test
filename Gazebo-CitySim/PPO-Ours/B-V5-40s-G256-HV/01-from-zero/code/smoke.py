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
  pi=CnnLstmPolicy(env.observation_space,env.action_space,lambda _:1e-4,features_extractor_class=train.SpatialMultiScaleFollowingCNN,features_extractor_kwargs=dict(features_dim=256),lstm_hidden_size=256,net_arch=dict(pi=[64],vf=[64]),log_std_init=-1.15).to('cuda')
  params=sum(p.numel() for p in pi.parameters())
  assert params==1753549 and pi.features_extractor.fusion[0].in_features==2560
  assert all((m.input_size,m.hidden_size,m.num_layers)==(256,256,1) for m in (pi.lstm_actor,pi.lstm_critic))
  with torch.inference_mode():
   f=pi.features_extractor
   im=torch.as_tensor(obs,device='cuda').unsqueeze(0).float()/255.
   base=f.stem(im)
   assert tuple(base.shape)==(1,24,54,54)
   assert tuple(f.shallow[0](base).shape)==(1,8,54,54)
   assert tuple(f.deep[0](base).shape)==(1,32,26,26)
   assert f.shallow[2] is not f.deep[2]
   for branch,size in [(f.shallow,54),(f.deep,26)]:
    assert type(branch[2]) is train.SpatialAttention and branch[3].output_size==(8,8)
    x=branch[:2](base)
    mask=branch[2].mask(x)
    assert tuple(mask.shape)==(1,1,size,size)
    assert torch.isfinite(mask).all() and mask.min()>=0 and mask.max()<=1 and mask.std()>0
    assert torch.allclose(branch[2](x),x*mask,atol=1e-6)
    print('G_ATTENTION_MASK',size,float(mask.min()),float(mask.max()),flush=True)
   shallow,deep=f.shallow(base),f.deep(base)
   assert (tuple(shallow.shape),tuple(deep.shape))==((1,512),(1,2048))
   assert shallow.abs().max()>0 and deep.abs().max()>0
   assert tuple(f(im).shape)==(1,256) and torch.equal(f(im),f.fusion(torch.cat((shallow,deep),1)))
   print('G_SHAPES_VERIFIED',base.shape,shallow.shape,deep.shape,f(im).shape)
  sample=torch.as_tensor(obs.copy(),device='cuda').unsqueeze(0).float()/255.
  pi.zero_grad(set_to_none=True)
  f(sample).square().mean().backward()
  for part in (f.shallow,f.deep):
   grad=part[2].conv.weight.grad
   assert grad is not None and torch.isfinite(grad).all() and grad.abs().max()>0
   print('G_GRADIENT_OK',float(grad.norm()),flush=True)
  pi.zero_grad(set_to_none=True)
  import io
  from stable_baselines3.common.vec_env import DummyVecEnv
  tmp=io.BytesIO()
  mini=RecurrentPPO('CnnLstmPolicy',DummyVecEnv([lambda:env]),n_steps=4,batch_size=4,seed=17,device='cuda',
      policy_kwargs=dict(features_extractor_class=train.SpatialMultiScaleFollowingCNN,features_extractor_kwargs=dict(features_dim=256),
                         lstm_hidden_size=256,net_arch=dict(pi=[64],vf=[64]),log_std_init=-1.15))
  mini.save(tmp)
  tmp.seek(0)
  restored=RecurrentPPO.load(tmp,device='cuda')
  assert type(restored.policy.features_extractor) is train.SpatialMultiScaleFollowingCNN
  assert all(torch.equal(v,restored.policy.state_dict()[k]) for k,v in mini.policy.state_dict().items())
  a0=mini.predict(obs,deterministic=True)[0]
  a1=restored.predict(obs,deterministic=True)[0]
  assert np.allclose(a0,a1,rtol=0,atol=1e-6) and np.isfinite(a1).all()
  print('G_SAVE_LOAD_OK',a1,flush=True)
  del restored,mini,tmp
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
  data=dict(visual_encoder="SpatialMultiScaleFollowingCNN",spatial_attention=train.SPATIAL_G_CONFIG,branch_dims=[512,2048],save_reload=True,steps=12,route=int(env.active_id),split=env.split,camera=read(R/'smoke/worker0/v5-camera.json'),obs=list(obs.shape),pool=[8,8],features=256,lstm_hidden_size=256,params=params,train_updates=0,ppo_gamma=train.GAMMA,gae_lambda=train.GAE_LAMBDA,torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
  emit(R/'smoke'/'verified.json',data)
  print('SMOKE_VERIFIED',data)
 finally: env.close()
if __name__=='__main__':main()
