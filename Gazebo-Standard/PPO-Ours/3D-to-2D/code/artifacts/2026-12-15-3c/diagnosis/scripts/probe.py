from pathlib import Path
import os,torch,numpy as np,json,zipfile,io,sys
from run_ground import RecurrentPPO
d=Path(os.environ['DIAG'])
j=Path(os.environ["JOB"])/'train'
p=Path(os.environ['PRIOR'])/'train'
b=Path(os.environ["BASE3B"])
torch.set_num_threads(1); torch.set_grad_enabled(False)
device='cuda'
torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
def state(path):
 with zipfile.ZipFile(path) as f:return torch.load(io.BytesIO(f.read("policy.pth")),map_location='cpu',weights_only=True)
def path(folder,n):
 return folder/f'update-{n:04}.zip' if n else b
policy=RecurrentPPO.load(b,device=device).policy.eval()
ss=[47006,48012,48015,47002,48006,48010,48008,48009]
xs=[np.load(d/f"cam{s}.npz") for s in ss]
N=max(len(x['rows']) for x in xs)
L=len(xs)
x=torch.zeros((L,N,3,144,256),device=device,dtype=torch.uint8)
rows=np.zeros((L,N,9))
mask=np.zeros((L,N),bool)
ent=np.zeros(L)
ext=np.zeros(L)
for i,v in enumerate(xs):
 t=len(v['rows'])
 x[i,:t]=torch.as_tensor(v['ims'],device=device)
 mask[i,:t]=True;rows[i,:t]=v['rows']
 ent[i]=v['enter'];ext[i]=v['exit']
ts=np.arange(N)/20
turn=mask&(ts>=ent[:,None])&(ts<ext[:,None])
pre=mask&(ts>=ent[:,None]-2)&(ts<ent[:,None])
openm=mask&(ts>=1)&(ts<ent[:,None]-2)
post=mask&(ts>=ext[:,None])
early=turn&(ts<ent[:,None]+3)
def encode(st):
 policy.load_state_dict(st)
 y=x.flatten(0,1)
 feat=[]
 for inp in (y,):
  for xb in inp.split(256):
   img=xb.float()/255.
   feat.append(policy.pi_features_extractor(torch.cat((img,img.flip(3)),dim=0)).reshape(2,-1,96))
 return torch.cat(feat,dim=1).reshape(2*L,N,96).permute(1,0,2).contiguous()
def predict(st,feat=None):
 if feat is None:feat=encode(st)
 else:policy.load_state_dict(st)
 out=policy.lstm_actor(feat)[0]
 a=policy.action_net(policy.mlp_extractor.forward_actor(out)).clip(-1,1)
 return a.permute(1,0,2).reshape(2,L,N,3).cpu().numpy()
def scale(a):
 v=a.copy()
 v[...,:2]*=1.6/np.maximum(1.,np.linalg.norm(a[...,:2],axis=-1,keepdims=True))
 v[...,2]*=1.5*180/np.pi
 return v
def met(a):
 y=scale(a)
 sym=y.mean(axis=0)
 def m(w,mask):return np.mean([np.mean(v[q],axis=0) for v,q in zip(w,mask)],axis=0)
 return np.stack([m(w,z) for z in (turn,pre,early,post,openm) for w in (sym,y[0])])
def line(tag,a):
 print(tag, ' '.join(f'{v:.3f}' for v in met(a)[[0,1,2,4,8],1:].flatten()),flush=True)
if __name__=='__main__':
 prev=state(p/'final.zip')
 old=predict(prev)
 print('max diff vs captured',np.max(abs(old[0][mask]-rows[mask,:3])),flush=True)
 assert np.max(abs(old[0][mask]-rows[mask,:3]))<.001
 print('sym turn, raw turn, sym pre, sym early, sym open (left,yaw deg/s)')
 actions={}
 for name,folder in [('J',j),('P',p)]:
  for n in range(31):
   st=state(path(folder,n))
   a=predict(st)
   line(name+str(n),a)
   actions[name+str(n)]=a
 np.savez(d/'actions.npz',**actions,rows=rows,mask=mask,turn=turn,pre=pre,openm=openm,early=early,post=post)
 for tag,base in [('prior',prev),('j8',state(path(j,8))),('3B',state(b))]:
  print('hybrid baseline',tag,flush=True)
  cur=state(j/'final.zip')
  f1=encode(base);f2=encode(cur)
  for i in range(8):
   which={k:(base if (k.startswith('lstm_actor') and i&2) or (k.startswith(('mlp_extractor.policy_net','action_net')) and i&4) else cur)[k] for k in cur}
   a=predict(which,f1 if i&1 else f2)
   line(tag+str(i),a)

