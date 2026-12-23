from probe import *
o=state(path(j,8));v=state(path(j,30))
def feats(st):
 policy.load_state_dict(st)
 tmp=x.flatten(0,1)
 by_layer={l:[] for l in [0,1,3,5,6,8,9]}
 for inp in tmp.split(128):
  a=inp.float()/255
  for ind,layer in enumerate(policy.pi_features_extractor.network):
   a=layer(a)
   if ind in by_layer:
    b=a.mean(dim=(2,3)) if a.ndim>2 else a
    by_layer[ind].append(b)
 return {l:torch.cat(b)[mask.reshape(-1)] for l,b in by_layer.items()}
old=feats(o);new=feats(v)
for l in old:
 a=old[l];z=new[l];diff=z-a
 frac=float((diff.mean(0)**2).sum()/(diff**2).sum(1).mean())
 scl=float((diff*a).sum()/(a*a).sum())
 print(l,'diff pct',round(float(diff.norm()/a.norm()*100),3),'common',round(frac,3),'gain',round(1+scl,4),'explained by scaling',round(float((scl*a).norm()**2/diff.norm()**2),4))
print('temporal trajectory')
for n in [0,4,8,14,15,16,20,22,26,30]:
 st=state(path(j,n))
 f=encode(st)[:,:L].transpose(0,1).reshape(-1,96)[mask.reshape(-1)]
 print(n,round(float(((f-old[9]).mean(0)*(new[9]-old[9]).mean(0)).sum()/((new[9]-old[9]).mean(0)**2).sum()),3))

