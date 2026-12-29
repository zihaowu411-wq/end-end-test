from common import *
from geometry import *
from dvat.config import MAX_RATE
from dvat.policy import RGBActor,Vision,ACTOR,FRAMES
from gymnasium import spaces
from types import SimpleNamespace
import copy
def make():
 torch.manual_seed(36562)
 sp=spaces.Box(0,255,(3,3,224,224),np.uint8)
 a=spaces.Box(-MAX_RATE,MAX_RATE,(4,),np.float32)
 e=SimpleNamespace(action_space=a,observation_space={'rgb':sp})
 models={m:loadmodel(m,e) for m in ('ppo','dv6','dv7')}
 return models,e
def randoms(models,e):
 from stable_baselines3.common.save_util import load_from_zip_file
 d,_,_=load_from_zip_file("models/ppo.zip",device='cpu')
 torch.manual_seed(1001)
 p=d['policy_class'](d['observation_space'],d['action_space'],lambda _:1e-4,**d['policy_kwargs'])
 r=RGBActor(e.observation_space['rgb'],e.action_space,list(ACTOR),Vision(e.observation_space['rgb']),FRAMES*512,normalize_images=False)
 for n,o in [('rppo',p),('rdv',r)]:
  models[n]=o.eval().requires_grad_(False).to('cuda')
def pack(x):
 return x.permute(0,2,3,1).flip(3).reshape(-1,3,224,224)
def ppact(model,h):
 return model.action_net(model.mlp_extractor.forward_actor(h)).clamp(-1,1)
def labels(t,idx,z):
 p=t[idx,:4];x,y,Z,A=p.T
 q=t[idx,4:8]
 c=np.cos(A);s=np.sin(A)
 def relative(raw):
  x,y,z,a,u,v,w=raw[:,:7].T
  C=np.cos(a);S=np.sin(a)
  return np.stack([C*(u-x)+S*(v-y),-S*(u-x)+C*(v-y),w-z],1)
 r=relative(t[idx]);f,l,u=r.T
 tar=np.stack([np.linalg.norm(r,axis=1),np.degrees(np.arctan2(l,f)),np.degrees(np.arctan2(u,np.hypot(f,l)))],1)
 # Occupancy on a 3-layer local grid. Axis-aligned collision boxes in the flight volume.
 b=local(p,5)
 def field(samples):
  a1,a2,a3=samples.T
  px=x[:,None]+c[:,None]*a1-s[:,None]*a2
  py=y[:,None]+s[:,None]*a1+c[:,None]*a2
  pz=Z[:,None]+a3
  d=np.full_like(px,1e3)
  for X,Y,U,hw,hd,hz in b:
   dx=abs(px-X)-hw;dy=abs(py-Y)-hd;dz=abs(pz-U)-hz
   d=np.minimum(d,np.sqrt(np.maximum(dx,0)**2+np.maximum(dy,0)**2+np.maximum(dz,0)**2))
  return d
 grid=np.array([[i*.5,j*.5,k] for i in range(1,9) for j in range(-4,5) for k in [-.75,0,.75]])
 occ=field(grid)<=.20
 # 9 candidate 2 m flying segments, 0.35m envelope, NO use for actual policy decisions.
 dirs=np.array([[np.cos(th)*np.cos(ph),np.sin(th)*np.cos(ph),np.sin(ph)] for th in np.deg2rad([-30,0,30]) for ph in np.deg2rad([-12,0,12])])
 paths=dirs[:,None]*np.linspace(.1,2,20)[None,:,None]
 safe=field(paths.reshape(-1,3)).reshape(len(x),9,20).min(2)>.35
 # Actual planar gap to nearest volume in the current flight layer.
 nearest=np.full(len(p),1e4)
 for X,Y,U,hw,hd,hz in b:
  g=gaps(p,(X,Y),(hw,hd));g[abs(Z-U)>hz+.055]=1e4
  nearest=np.minimum(nearest,g)
 rem=len(t)-idx
 risk=(rem[:,None]<=np.array([10,20,30,40]))&z['focus_hit']
 vel=r-relative(t[np.maximum(0,idx-5)])
 targets=np.column_stack((tar,nearest,occ,safe,risk))
 return dict(y=targets.astype('f'),ideal=np.column_stack([r,vel]).astype('f'),left=rem,site=z['site'],focus_hit=z['focus_hit'],kind=z['kind'])
@torch.inference_mode()
def process(f,models,check=False):
 z,t=None,None
 with np.load(f) as d:t=d['trace'];z=json.loads(str(d['summary']))
 n=len(t);idx=np.arange(n-5,-1,-5)[::-1].copy()
 a=np.memmap('rgb/%s-%d.dat'%(z['split'],z['route']),mode='c',dtype=np.uint8,shape=(n,3,224,224))
 feats=labels(t,idx,z)
 x=torch.from_numpy(a).cuda()
 frames=pack(x[torch.tensor(np.maximum(idx[:,None]-[2,1,0],0).ravel(),device='cuda')]).view(-1,3,3,224,224)
 for k,m in models.items():
  if k.endswith('ppo'):
   feat=torch.cat([m.features_extractor(q.float()/255.) for q in x.split(100)])
   h,_=m.lstm_actor(feat[:,None]);h=h[:,0]
   feats[k+'_vision']=feat[idx].cpu().numpy();feats[k]=h[idx].cpu().numpy()
   if k=='ppo':
    act=ppact(m,h).cpu().numpy()
    feats['replay_max']=float(abs(act-t[:,8:12]).max())
    assert feats['replay_max']<.002,feats['replay_max']
  else:
   feats[k]=torch.cat([m.features_extractor(q) for q in frames.split(24)]).cpu().numpy()
   if check:
    ref=np.array([np.ascontiguousarray(u.transpose(1,2,0)[:,:,::-1]).reshape(3,224,224) for u in a[idx[0]-2:idx[0]+1]]) if idx[0]>=2 else None
    if ref is not None:assert np.array_equal(frames[0].cpu().numpy(),ref)
    if k!='rdv':
     test=frames[:1]
     pred=torch.tanh(m.mu(m.latent_pi(torch.from_numpy(feats[k][:1]).cuda()))).cpu().numpy()[0]*MAX_RATE
     pred0=infer(m,test[0].cpu().numpy());print(k,pred,pred0,abs(pred0-pred).max());assert np.allclose(pred0,pred,atol=.002)
 return feats
if __name__=='__main__':
 models,e=make();randoms(models,e)
 for m in models:print(m,sum(q.numel() for q in models[m].parameters()))
 out=P('features');out.mkdir(exist_ok=True)
 checking=True
 while True:
  got=False
  for f in sorted(P('results').glob('ppo-C-*/*.npz')):
   path=out/(f.parent.name.split('-')[-1]+'-'+f.name)
   if path.exists():continue
   values=process(f,models,checking)
   checking=False
   with path.with_suffix('.part').open('wb') as g:np.savez(g,**values)
   path.with_suffix('.part').rename(path)
   print(path,len(values['y']),values['replay_max'],flush=True)
   got=True
   time.sleep(.45)
  if len(list(out.glob('*.npz')))>=164:break
  if not got:time.sleep(10)

