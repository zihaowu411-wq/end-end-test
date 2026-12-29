from attention import *
from probes import ds,reg
def extract(f,models):
 i=int(f.stem)
 with np.load(f'results/ppo-C-val/{i}.npz') as d:
  t=d['trace'];z=json.loads(str(d['summary']))
 with np.load(f) as data:raw=data['images'][:,[0,1,2,7,8]].copy()
 x=torch.from_numpy(raw).cuda().flatten(0,1)
 state=pphistory(models['ppo'],t,i)
 d={'focus':z['focus_hit'],'kind':z['kind'],'i':i}
 with torch.no_grad():
  for name,model in models.items():
   if name=='ppo':
    v=model.features_extractor(x.flatten(0,1).float()/255.).view(len(x),3,-1)
    h,_=model.lstm_actor(v.transpose(0,1).contiguous(),tuple(s.repeat_interleave(5,dim=1) for s in state))
    d['ppo_vision']=v[:,-1].cpu().numpy().reshape(4,5,-1)
    d['ppo']=h[-1].cpu().numpy().reshape(4,5,-1)
   else:
    d[name]=model.features_extractor(pack(x.flatten(0,1)).reshape(-1,3,3,224,224)).cpu().numpy().reshape(4,5,-1)
 return d
def collect():
 out=P('intervene');out.mkdir(exist_ok=True)
 models,e=make()
 while True:
  for f in sorted(P('counterfactual').glob('*.npz')):
   path=out/f.name
   if path.exists():continue
   d=extract(f,models)
   with path.with_suffix('.part').open('wb') as h:np.savez(h,**d)
   path.with_suffix('.part').rename(path)
   print(f.name,flush=True);time.sleep(.45)
  if len(list(out.glob('*.npz')))==100:break
  time.sleep(7)
def evaluate():
 meta=json.loads(P('results/probe-final.json').read_text());s=ds()
 data=[dict(np.load(f)) for f in sorted(P('intervene').glob('*.npz'))];assert len(data)==100
 data=[d for d in data if bool(d['focus'])]
 yy=s['y'][:,-4:];pred={};metrics={}
 print('pairs',len(data))
 for k in ['ppo_vision','ppo','dv6','dv7']:
  inp=np.array([d[k] for d in data]);x=s[k];shape=inp.shape
  train=s['group']==0
  v=np.vstack([x[train],inp.reshape(-1,shape[-1])]);y=np.vstack([yy[train],np.zeros((len(v)-train.sum(),4))])
  o=next(reg(v,y,np.arange(len(y))<train.sum(),[meta[k]['alpha'][-1]]))[train.sum():].reshape(*shape[:-1],4)
  p=np.stack([o[:,j,:,j] for j in range(4)],1);pred[k]=p
  cut=np.array([c['cut'] for c in meta[k]['alarm']])
  diff=p[:,:,:]-p[:,:,:1]
  a=(p>cut[None,:,None])
  metrics[k]=dict(order=(np.mean(diff<0,0)).tolist(),difference=np.mean(-diff,0).tolist(),positive=np.mean(a,0).tolist(),significant=np.mean(-diff>np.abs(diff[:,:,4:5]),0).tolist())
  print(k,'C>A C>B',np.round((diff[:,:,1:3]<0).mean(0),2).T,'alarm C/A/B',np.round(a[:,:,:3].mean((0,1)),3))
 P('results/paired-risk.json').write_text(json.dumps(metrics,indent=1))
 np.savez('results/paired-risk.npz',**pred,route=[d['i'] for d in data])
if __name__=='__main__':
 if len(sys.argv)==1:collect()
 else:evaluate()
