from common import *
def trial(e,m,model,i,out,keep):
 start=time.time()
 seed=int(e.bank["seeds"][i])
 obs,info=e.reset(seed=seed,options=dict(route_id=i))
 assert e.active_id==i and e.duration==800
 b=e.bank['poses'][i]; a=e.bank['starts'][i]
 with e.condition:_,p,t=e.poses[-1]
 assert np.max(abs(toxyz(p)-a[[0,1,3]]))<.02 and np.max(abs(toxyz(t)-b[0,[0,1,3]]))<.02
 assert abs(math.remainder(p.yaw-a[2],math.tau))<.035 and abs(math.remainder(t.yaw-b[0,2],math.tau))<.035
 assert e.image_stamp<=e.sim_stamp+8
 trace=[];state=None;drift=0.;labels=[]
 frames=open(P('rgb')/f'{e.split}-{i}.dat.part','wb',buffering=2097152) if keep else None
 tim=[]
 for j in range(1,801):
  before=e.image_stamp; old=e.sim_stamp
  pre=pose(p)+pose(t)
  if keep:
   assert obs.shape==(3,224,224) and obs.dtype==np.uint8
   frames.write(np.ascontiguousarray(obs).data)
  if m=='ppo':
   act,state=model.predict(obs,state=state,episode_start=np.array([j==1]),deterministic=True)
  else:act=infer(model,obs['rgb'])
  obs,_,done,trunc,info=e.step(act)
  if e.image_stamp<=before or e.image_stamp>e.sim_stamp+8:raise RuntimeError(('image',i,j,e.image_stamp,e.sim_stamp,before))
  tim.append((e.sim_stamp-old,e.image_stamp-before,e.sim_stamp-e.image_stamp))
  with e.condition:
   stamp,p,t=e.poses[-1]
   if info['collision']:labels=[l for s,f,g in e.labels if old<s<=stamp for l in (f.split('::')[-1],g.split('::')[-1])]
  col=bool(info['collision']); bound=bool(e.outside(p)); de=bool(info.get('distance_event'))
  drift=max(drift,float(np.linalg.norm(b[j,[0,1,3]]-toxyz(t))))
  if drift>.03 and not col:raise RuntimeError(('drift',i,j,drift))
  fail=col or bound or de or ((done or trunc) and j<800)
  delta=toxyz(t)-toxyz(p);c,s=math.cos(p.yaw),math.sin(p.yaw)
  R=np.array([[c,-s,0],[s,c,0],[0,0,1]]) if m=='ppo' else rotation(e.flight.attitude)
  xyz=delta@R;x,y,z=xyz-[e.camera_x,0,0]
  origin=toxyz(p)+e.camera_x*R[:,0]
  los=cityb.Pose(origin[0]-e.camera_x*c,origin[1]-e.camera_x*s,p.yaw,origin[2]) 
  fov=x>0 and max(abs(y),abs(z))<=x
  occ=fov and bool(cityb.blocked(los,t) or any(blocked_by_post(*origin[:2],t.x,t.y,*u) for u in e.posts))
  vis=fov and not occ; gap=np.linalg.norm(delta);eff=vis and 1.5<=gap<=2.5 and not fail
  trace.append(pre+list(act)+pose(p)+pose(t)+list(xyz)+[vis,occ,eff,gap,abs(delta[2])])
  if done or trunc or fail:break
 trace=np.array(trace)
 if keep:
  frames.close();P(frames.name).rename(P(frames.name).with_suffix(''))
 scores=paper_scores(*trace[:,20:23].T)
 safe=j==800 and not fail
 effn=int(trace[:,25].sum())
 row=dict(model=m,split=e.split,variant=e.variant,route=i,seed=seed,site=e.site_id,mode=e.route_label,kind='building' if e.bank['params'][i,4]==90 else 'lamp',focus=e.focus_name,labels=sorted(set(labels)),focus_hit=e.focus_name in labels,steps=j,success=bool(safe and effn>=760),complete=bool(safe),collision=col,boundary=bound,distance_event=de,etr=effn/800,visible=trace[:,23].sum()/800,occ=trace[:,24].sum()/800,mae=np.mean(abs(trace[:,26]-2)),height=np.mean(trace[:,27]),scores=(scores.sum(axis=0)/800).tolist(),drift=drift,elapsed=time.time()-start,bank=e.bank_sha256)
 tmp=out.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,trace=trace,tim=tim,summary=json.dumps(row))
 tmp.rename(out)
 print(m,e.variant,e.split,i,e.route_label,j,int(col),int(safe),effn,round(row['elapsed'],1),flush=True)
if __name__=='__main__':
 m,variant,split,name,n,N=sys.argv[1:7]
 goals=ids(split,int(N));n=int(n)
 if variant!='C':goals=goals[::2]
 requests=goals[int(name)::n]
 root=P('results')/(m+'-'+variant+'-'+split)
 root.mkdir(parents=True,exist_ok=True)
 tag=root.name+'-'+name
 e=None
 try:
  todo=[i for i in requests if not (root/f'{i}.npz').exists()]
  if todo:
   e=(PP if m=='ppo' else DV)((P('sim')/tag).resolve(),split,variant)
   model=loadmodel(m,e)
   print(tag,len(todo),e.observation_space,flush=True)
   for i in todo:trial(e,m,model,i,root/f'{i}.npz',m=='ppo' and variant=='C')
 finally:
  if e:e.close()

