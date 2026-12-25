import numpy as np, itertools, json, os
from pathlib import Path as P
d=np.load('scenes/train.npz')
p=d['poses']
xy=p[:,:,:2];md=d['modes']
labels=['straight','small_turn','large_turn','smooth_curve','multi_turn','s_curve']
turn=np.rad2deg(abs(np.diff(p[:,:,2],axis=1)).sum(1));width=abs(np.ptp(xy,1))
print([(h,int(sum(md[:,0]==h)),np.round(np.percentile(turn[md[:,0]==h],[0,50,100]),1).tolist()) for h in labels])
# Prefer clear separation on the zoomed-out map. All panels use original test-free training data.
centres=(xy.min(1)+xy.max(1))/2
length=np.linalg.norm(np.diff(xy,axis=1),axis=2).sum(1)
choices=np.full((6,6),-1,int);scores=np.full((6,6),-1e4)
for i,h in enumerate(labels):
 for k,(x,y) in enumerate(itertools.product((-24,24),(26,0,-26))):
  m=(md[:,0]==h)&(md[:,1]==['constant','variable','constant','variable','variable','variable'][i])&(md[:,2]==['level','rise','descend','sinusoid','rise','sinusoid'][i])
  w=width
  rarity=[0,turn/12,turn/30,turn/20,turn/15,np.minimum(320,turn)/65][i]
  score=(.13*length+rarity+.14*np.minimum(w[:,0],w[:,1])-.43*np.linalg.norm(centres-[x,y],axis=1)-.6*np.maximum(w[:,1]-18,0)-np.maximum(abs(xy).max((1,2))-44,0)*2)
  score[~m]=-1e5
  scores[i,k]=score.max();choices[i,k]=score.argmax()
best=(-1e10,None)
for order in itertools.permutations(range(6)):
 ix=choices[np.arange(6),order]
 score=sum(scores[np.arange(6),order])
 a=xy[ix,::40,:]
 dm=np.linalg.norm(a[:,None,:,None,:]-a[None,:,None,:,:],axis=-1).min((2,3))[np.triu_indices(6,1)]
 score-=np.maximum(8-dm,0).sum()*2
 if score>best[0]:best=(score,ix)
ids=best[1]
for i in ids:print(i,'/'.join(md[i]),round(turn[i],1),np.round(xy[i,::200],1).tolist(),round(length[i],1))
P('plots/selection.json').write_text(json.dumps(ids.tolist()))
