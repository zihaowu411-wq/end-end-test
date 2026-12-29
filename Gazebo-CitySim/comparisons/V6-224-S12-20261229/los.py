from geometry import *
def affected(p,t,c,h):
 # Segment against the axis-aligned horizontal silhouette (obstacle spans flight heights).
 cam=p[:,:2]+.27*np.stack([np.cos(p[:,3]),np.sin(p[:,3])],1)
 # Bound all X3 points by a 39 cm disk. Entire segment must avoid the expanded obstacle.
 d=t[:,:2]-cam
 d[abs(d)<1e-10]=1e-10
 a,b=[(np.asarray(c)+s*(np.array(h)+.39)-cam)/d for s in [-1,1]]
 bad=np.maximum(np.minimum(a,b).max(1),0)<=np.minimum(np.maximum(a,b).min(1),1)
 return bool(bad.any())
def main():
 D=dict(np.load('v6/routes/val.npz'));res=[];sites=[]
 for file in sorted(P('attention').glob('*.npz')):
  i=int(file.stem);par=D['params'][i]
  _,c,h,_=focus_box(int(par[0]),par)
  with np.load(file) as f:
   if not f['focus_hit']:continue
   s=f['shift'];act=np.array([f[m+'_act'] for m in ('ppo','dv6','dv7')])
  t=np.load('results/ppo-C-val/%d.npz'%i)['trace']
  # Conditions A and B are matched in image history and pose; test if enough free space for the whole sight line.
  for j,L in enumerate([10,20,30,40]):
   q=t[-L-2:-L+1]
   if affected(q[:,:4],q[:,4:8],c,h) or affected(q[:,:4],q[:,4:8],np.array(c)+s[j,2,:2],h):continue
   y=act[:,j]
   rms=lambda k:np.sqrt(((y[:,0]-y[:,k])**2).mean(1))
   res.append(np.array([rms(k) for k in [1,2,7,8]]))
   sites.append([i,L,int(par[4]==90)])
 x=np.array(res);idx=np.array(sites)
 print('clear target',x.shape,'routes',len(np.unique(idx[:,0])), 'building',idx[:,2].sum())
 print('mean',x.mean(0).T.round(5),'median',np.median(x,axis=0).T.round(5))
 if len(list(P('attention').glob('*.npz')))==100:np.savez('results/visibility-control.npz',ix=idx,changes=x)
if __name__=='__main__':main()
