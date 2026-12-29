from attention import *
# Robustness: same-sized, non-overlapping patches with background matched to obstacle eccentricity.
def patches(obj,tar,delta):
 def pool(a):
  a=np.pad(a.astype('i').cumsum(0).cumsum(1),((1,0),(1,0)))
  return a[16:,16:]-a[16:,:-16]-a[:-16,16:]+a[:-16,:-16]
 y,x=np.mgrid[:209,:209];r=np.hypot(x-104,y-104)
 def best(score):
  a,b=np.unravel_index(score.argmax(),score.shape)
  v=np.zeros_like(obj);v[a:a+16,b:b+16]=1;return v,a,b
 to=pool(tar);ob=pool(obj)
 t,_,_=best(to-2*ob-.02*r)
 o,a,b=best(ob-2*to-2*abs(y-104)-.35*abs(x-104)-500*(pool(t)>0))
 back=pool(delta|obj|tar|o|t)
 c,i,j=best(-1000*(back!=0)-abs(r-r[a,b])-abs(y-a)*.03)
 valid=ob[a,b]>=32 and not to[a,b] and back[i,j]==0 and abs(r[i,j]-r[a,b])<=6 and (t*tar).sum()>=12 and not (t*obj).any()
 return np.array([t,o,c]),valid
def main():
 models,_=make();outs=[];scores=[];usable=[];ix=[]
 for f in sorted(P('attention').glob('*.npz')):
  data=np.load(f);i=int(f.stem)
  if not data['focus_hit']:continue
  cf=np.load(f'counterfactual/{i}.npz')['images']
  ref=cf[:,0]
  t=np.load(f'results/ppo-C-val/{i}.npz')['trace']
  h=pphistory(models['ppo'],t,i)
  areas=data['areas'];batch=[];s=[]
  for k in range(4):
   delta=np.abs(ref[k,2].astype(float)-cf[k,1,2]).max(0)>9
   masks,ok=patches(areas[k,1],areas[k,0],delta)
   usable.append(ok);ix.append([i,k])
   fill=ref[k].mean((0,2,3)).round().astype('uint8')
   inp=np.where(masks[:,None,None],fill[None,None,:,None,None],ref[k,None])
   batch.append(np.concatenate([ref[k:k+1],inp]))
   s.append([(data[m+'_heat'][k].astype(float)*masks).sum((1,2))/256 for m in models])
  x=torch.from_numpy(np.array(batch)).cuda().flatten(0,1);action=[]
  for key,m in models.items():
   a=pred(m,key,x,h).reshape(4,4,4)
   action.append(np.sqrt(((a[:,1:]-a[:,:1])**2).mean(-1)))
  outs.append(np.stack(action,1));scores+=s
  time.sleep(.35)
 o=np.concatenate(outs);s=np.array(scores)
 print('valid',sum(usable),'gradcam',s[usable].mean(0),'action rms',o[usable].mean(0))
 np.savez('results/matched-occlusion.npz',rms=o,sal=s,ok=usable,indices=ix)
if __name__=='__main__': main()
