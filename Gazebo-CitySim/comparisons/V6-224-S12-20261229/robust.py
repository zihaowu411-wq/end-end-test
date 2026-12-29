import numpy as np,json
from pathlib import Path as P
def contrast(x,r):
 idx=np.unique(r)
 vals=np.array([x[r==k].mean(0) for k in idx])
 counts=np.array([(r==k).sum() for k in idx])
 w=np.random.default_rng(36562).multinomial(len(idx),np.ones(len(idx))/len(idx),2000)*counts
 s=np.einsum('nk,kij->nij',w,vals)/w.sum(-1)[:,None,None]
 return dict(n=len(r),routes=len(idx),mean=x.mean(0).tolist(),median=np.median(x,axis=0).tolist(),ci=np.quantile(s,[.025,.975],axis=0).tolist())
m=np.load('results/matched-occlusion.npz');v=m['ok']
r=m['indices'][v,0];a=m['rms'][v];s=m['sal'][v]
b=np.load('results/visibility-control.npz')
c=b['changes'].transpose(0,2,1)
out=dict(model_order=['ppo','dv6','dv7'],occlusion=contrast(a,r),gradcam=contrast(s,r),occlusion_diff=contrast(a[:,:,[0,1]]-a[:,:,[1,2]],r),cf=contrast(c,b['ix'][:,0]),cf_diff=contrast(c[:,:,:2]-c[:,:,2:3],b['ix'][:,0]))
print(len(r),'views',out['occlusion']['routes'],'routes')
for k in ['occlusion_diff','cf_diff']:print(k,np.round(out[k]['ci'],5))
P('results/robustness.json').write_text(json.dumps(out,indent=1))

