from probe import *
import itertools
def summarise(tag,a):
 y=scale(a)
 def avgq(mask):return np.array([np.mean(v[t],axis=0) for v,t in zip(y[0],mask)])[:,1:]
 t=avgq(turn);t[:4,1]=t[:4,1]
 print(tag,'right/left yaw, overall yaw, pre yaw',*(round(u,2) for u in (t[:4,1].mean(),t[4:,1].mean(),t[:,1].mean(),avgq(pre)[:,1].mean())),flush=True)
 return t
arr=np.load(d/'actions.npz')
for n in (0,1,3,6,8,9,10,12,16,18,20,22,25,27,29,30):
 summarise('J'+str(n),arr['J'+str(n)])
for n in (8,16,30):
 summarise('P'+str(n),arr['P'+str(n)])
print('Per seed')
for i,s in enumerate(ss):
 print(s,*(round(float(a),3) for k in ['J0','J8','J30','P30'] for a in scale(arr[k])[0,i][turn[i]].mean(axis=0)[1:]))
start=state(path(j,8));final=state(path(j,30))
def combine(start,end,layers):
 return {k:(start[k] if 'features_extractor.network.' in k and int(k.split('.')[-2]) in layers else end[k]) for k in end}
for ids in [[0],[2],[4],[8],[0,2,4],[0,2],[4,8]]:
 both=combine(start,final,ids)
 a=predict(both)
 summarise(str(ids),a)
for key in ('J0','J8','J16','J30','P30'):
 v=scale(arr[key])[0]
 prior_visible=np.ones_like(mask)
 prior_visible[:,1:]=rows[:,:-1,5]==1
 prior_fov=np.ones_like(mask)
 prior_fov[:,1:]=rows[:,:-1,4]==1
 for typ,w in [('visible',prior_visible & mask),('blocked',~prior_visible & prior_fov & mask)]:
  av=v[w].mean(axis=0)
  print(key,typ,int(w.sum()),av.round(3))

