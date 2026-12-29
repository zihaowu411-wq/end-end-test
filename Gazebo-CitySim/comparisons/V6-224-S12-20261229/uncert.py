from pathlib import Path as P
import numpy as np,json
def boot():
 f=dict(np.load('results/pred-final.npz'));y=f['y'];r,ix=np.unique(f['route'],return_inverse=True)
 g=np.random.default_rng(36562)
 # Stratify by obstacle, resample whole route IDs, preserving all its frames.
 lamps=np.array([f['kind'][ix==i][0] for i in range(len(r))])
 b=1000;w=np.zeros((b,len(r)))
 for group in [0,1]:
  ids=np.flatnonzero(lamps==group)
  w[:,ids]=g.multinomial(len(ids),np.ones(len(ids))/len(ids),size=b)
 def route_sum(v):return np.bincount(ix,weights=v)
 def rap(y,p):
  order=np.argsort(-p);z=y[order];s=p[order]
  last=np.flatnonzero(np.r_[np.diff(s)!=0,True])
  # reduce to score thresholds containing positive examples
  prev=np.r_[-1,last[:-1]]
  keep=(np.cumsum(z)[last]-np.r_[0,np.cumsum(z)[last[:-1]]])>0
  rows=last[keep];zi=ix[order]
  M=np.zeros((len(z),len(r)),np.float32);M[np.arange(len(z)),zi]=1
  pos=np.cumsum(M*z[:,None],0)[rows];tot=np.cumsum(M,0)[rows]
  tp=w@pos.T;n=w@tot.T
  return (np.diff(tp,prepend=0,axis=1)*tp/n.clip(1)).sum(1)/tp[:,-1].clip(1)
 def calc(k):
  p=f[k]
  mae=(w@route_sum(abs(y[:,3]-p[:,3])))/(w@route_sum(np.ones(len(y))))
  low=json.loads(P('results/probe-final.json').read_text())[k]['thresholds'][0]
  t=y[:,4:-13]>0;v=p[:,4:-13]>=low
  iou=(w@route_sum((v&t).sum(1)))/(w@route_sum((v|t).sum(1)))
  return np.array([mae,iou]+[rap(y[:,j],p[:,j]) for j in range(-4,0)])
 s={k:calc(k) for k in ['ppo','rppo','ppo_vision','dv6','dv7','rdv','ideal']}
 ci=lambda z:np.quantile(z,[.025,.975],axis=1).T.round(5).tolist()
 out={k:ci(v) for k,v in s.items()}
 for a,b in [('ppo','rppo'),('dv6','rdv'),('dv7','rdv'),('ppo','ppo_vision'),('ppo','ideal'),('dv7','ideal'),('dv6','ideal')]:
  out[a+'-'+b]=ci(s[a]-s[b])
  print(a,b,np.round(out[a+'-'+b],3).ravel())
 P('results/route-bootstrap.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':boot()
