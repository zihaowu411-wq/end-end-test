import numpy as np,json
from pathlib import Path as P
def main():
 files=sorted(P('attention').glob('*.npz'))
 cats=[];raw=[];ids=[];out={}
 def avg(x,idx):
  s=x[idx]
  return [round(float(k),6) for k in np.atleast_1d(s.mean(axis=0))]
 for f in files:
  with np.load(f) as d:
   cats.append(str(d['kind']))
   raw.append({k:d[k] for k in d.files if k not in ['areas','masks'] and '_heat' not in k})
   ids.append(int(f.stem))
 d={k:np.array([v[k] for v in raw]) for k in raw[0]}
 z=d['shift'];mask=d['usable'].astype(bool)
 actual=d['focus_hit'].astype(bool)
 print('n',len(raw),'paired pre-impact',actual.sum(),'masks usable',mask[actual].sum(),'pose err',d['poseerr'].max(),'margin',d['margin'].min(),'rgb MAD',d['depdiff'].mean())
 out['audit']=dict(n=len(raw),focus=int(actual.sum()),usable=int(mask[actual].sum()),poseerr=float(d['poseerr'].max()),margin=float(d['margin'].min()),rgbMAD=float(d['depdiff'].mean()))
 # Control changes measured in [-1,1] on each of four actuator channels, RMS per action.
 for model in ['ppo','dv6','dv7']:
  a=d[model+'_act'];s=d[model+'_sal']
  change=np.mean((a-a[:,:,:1])**2,axis=3)**.5
  diff=lambda i,j:np.mean((a[:,:,i]-a[:,:,j])**2,axis=2)**.5
  lateral=diff(3,4);depth=diff(5,6);rm=diff(0,1);relocate=diff(0,2)
  da=np.stack([rm,relocate,lateral,depth,diff(0,7),diff(0,8)],-1)
  validlr=(np.linalg.norm(z[:,:,3,:2],axis=-1)>.045)&(np.linalg.norm(z[:,:,4,:2],axis=-1)>.045)
  validnf=(np.linalg.norm(z[:,:,5,:2],axis=-1)>.045)&(np.linalg.norm(z[:,:,6,:2],axis=-1)>.045)
  out[model]={}
  for name in ['both','lamp','building']:
   who=(actual if name=='both' else (actual&(np.array(cats)==name)))
   ix=np.broadcast_to(who[:,None],mask.shape)
   choose=mask&ix
   count=int(choose.sum())
   sc=avg(s,choose)
   sc2=avg(change[:,:,9:],choose)
   dx=avg(da,ix)
   dx[2]=avg(lateral,ix&validlr)[0];dx[3]=avg(depth,ix&validnf)[0]
   gap=change[:,:,9]-change[:,:,10]
   ci=[]
   gen=np.random.default_rng(36562)
   samples=np.flatnonzero(who);samples=gen.choice(samples,(2000,len(samples)),replace=True)
   for xx,mm in [(gap,choose),(rm-da[:,:,4],ix),(relocate-da[:,:,4],ix)]:
    b=((xx*mm).sum(1)[samples].sum(1)/np.maximum(mm.sum(1)[samples].sum(1),1))
    ci.append(np.quantile(b,[.025,.975]).tolist())
   out[model][name]=dict(n=count,gradcam=sc,occlusion=sc2,counterfactual=dx,lr=int((ix&validlr).sum()),nf=int((ix&validnf).sum()),ci=ci,byTime=[avg(da[:,j,:],who) for j in range(4)])
   if name=='both':print(model,'cam',np.round(sc,3),'mask',np.round(sc2,4),'cf',np.round(dx,5),'CI',np.round(ci,4).ravel())
 if len(files)==100:
  P('results/sensitivity.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
