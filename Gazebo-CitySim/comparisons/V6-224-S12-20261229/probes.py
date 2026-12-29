import numpy as np,json,sys,os
from pathlib import Path as P
from collections import Counter
import torch
torch.set_num_threads(1)
keys=['ideal','rppo_vision','ppo_vision','rppo','ppo','rdv','dv6','dv7']
def ds():
 data={k:[] for k in keys+['y','group','rem','route','kind','hit']}
 S=Counter();mx=[]
 for i,f in enumerate(sorted(P('features').glob('*.npz'))):
  with np.load(f) as a:
   val=f.name.startswith('val-');site=int(a['site']);S[(val,site)]+=1
   assert (site in [0,8])==val
   g=2 if val else int(site==7)
   mx.append(float(a['replay_max']))
   for k in keys+['y']:data[k].append(a[k])
   n=len(a['y'])
   data['rem'].append(a['left'])
   for k,v in zip(('group','route','kind','hit'),(g,int(f.stem.split('-')[1]),int(str(a['kind'])=='lamp'),int(a['focus_hit']))):
    data[k].append(np.full(n,v))
 print('split',S,'max action diff',max(mx))
 return {k:np.concatenate(v) for k,v in data.items()}
def reg(x,y,train,lambdas):
 # Linear ridge probe, standardized using fitting sites alone. Average objective normalized by feature dimension.
 X=torch.tensor(x,dtype=torch.float64,device='cuda')
 Y=torch.tensor(y,dtype=torch.float64,device='cuda')
 sd,m=torch.std_mean(X[train],dim=0)
 X=(X-m)/sd.clamp(min=1.e-5)
 X=X.clamp(-10,10)
 t=X[train];target=Y[train];b=target.mean(0)
 gram=t.T@t;xy=t.T@(target-b)
 scale=gram.trace()/len(t[0])
 for alpha in lambdas:
  W=torch.linalg.solve(gram+torch.eye(gram.size(0),dtype=X.dtype,device='cuda')*scale*alpha,xy)
  yield (X@W+b).cpu().numpy()
def ap(y,p):
 order=np.argsort(-p,kind='stable')
 z=y[order]
 i=np.flatnonzero(np.r_[np.diff(p[order])!=0,1])
 true=np.cumsum(z)[i]
 return float(np.sum(np.diff(np.r_[0,true])*true/(i+1))/max(1,true[-1]))
def f1(y,p):
 return float(2*(y*p).sum()/max((y.sum()+p.sum()),1))
def opt(y,p):
 return float(max(np.linspace(.05,.95,37),key=lambda t:f1(y,p>=t)))
def metrics(y,p,mask,thresholds):
 v=y[mask];q=p[mask]
 mae=abs(v[:,:4]-q[:,:4]).mean(0)
 occ=v[:,4:-13]>0;pr=q[:,4:-13]>=thresholds[0]
 safe=v[:,-13:-4]>0;trav=q[:,-13:-4]>=thresholds[1]
 return dict(mae=mae.tolist(),iou=float((occ&pr).sum()/max(1,(occ|pr).sum())),trav=f1(safe,trav),blocked=f1(~safe,~trav),falseSafe=float(trav[~safe].mean()),ap=[ap(u,r) for u,r in zip(v[:,-4:].T,q[:,-4:].T)])
def alarm(data,y,p,c,v):
 rem=data['rem'];route=data['route'];out=[]
 for k,h in enumerate([10,20,30,40]):
  score=p[:,k-4]
  cut=np.quantile(score[c&(y[:,k-4]==0)],.95)
  a=score>cut;pos=(y[:,k-4]==1)
  hit=v&pos
  exact=v&(rem==h)&(data['hit']==1)
  lead=[]
  for i in np.unique(route[hit]):
   w=hit&(route==i)&a
   lead.append(float(np.max(rem[w])/20) if np.any(w) else 0.)
  out.append(dict(h=h/20,recall=float(a[hit].mean()),at_h=float(a[exact].mean()),fpr=float(a[v&~pos].mean()),first=float(np.mean(lead)),early_given_detect=float(np.mean([z for z in lead if z>0])) if sum(lead)>0 else 0,detect=float(np.mean(np.asarray(lead)>0)),cut=float(cut)))
 return out
def main():
 data=ds()
 y=data['y'];train,cal,val=(data['group']==i for i in range(3))
 print('frames',train.sum(),cal.sum(),val.sum(),'risks',y[val,-4:].mean(0),'safe',y[val,-13:-4].mean())
 assert int(train.sum())>0 and int(cal.sum())>0
 out={};dump={k:data[k][val] for k in ['route','rem','kind','hit','y']}
 for name in keys:
  best=np.full(4,-1e6);p=np.zeros_like(y)
  ix=[slice(0,3),slice(3,4),slice(4,-13),slice(-13,-4),slice(-4,None)]
  best=np.full(len(ix),-1e6);al=[0]*len(ix)
  for alpha,pp in zip([.01,.1,1.,10.],reg(data[name],y,train,[.01,.1,1.,10.])):
   vals=metrics(y,pp,cal,[.5,.5])
   score=[-np.mean(abs(y[cal,:3]-pp[cal,:3])/np.std(y[train,:3],axis=0).clip(.01)), -vals['mae'][3],-np.mean((pp[cal,4:-13]-y[cal,4:-13])**2),-np.mean((pp[cal,-13:-4]-y[cal,-13:-4])**2),np.mean(vals['ap'])]
   for j,r in enumerate(score):
    if r>best[j]:
     best[j]=r;al[j]=alpha;p[:,ix[j]]=pp[:,ix[j]]
  th=[opt(y[cal,4:-13],p[cal,4:-13]),1-opt(1-y[cal,-13:-4],1-p[cal,-13:-4])]
  m=metrics(y,p,val,th)
  out[name]=dict(overall=m,lamp=metrics(y,p,val&(data['kind']==1),th),building=metrics(y,p,val&(data['kind']==0),th),alarm=alarm(data,y,p,cal,val),alpha=al,thresholds=th)
  dump[name]=p[val]
  print(name,np.round([*m['mae'],m['iou'],m['trav'],m['blocked'],m['falseSafe'],*m['ap']],3))
 out['counts']=[int(z.sum()) for z in (train,cal,val)]
 root=P('results')
 suffix='final' if len(list(P('features').glob('*.npz')))==164 else 'partial'
 (root/f'probe-{suffix}.json').write_text(json.dumps(out,indent=1))
 np.savez_compressed(root/f'pred-{suffix}.npz',**dump)
if __name__=='__main__':main()
