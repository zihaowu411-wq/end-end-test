from cf import *
from run import trial
class Paired(CF):
 def __init__(self,*a,**kwargs):
  super().__init__(*a,**kwargs)
  self.frozen_geo=cityb.geo.copy()
  for j in ids()[:8]:focus_box(int(self.bank['site'][j]),self.bank['params'][j])
 def place(self,i,variant):
  # Restore last scene, then apply the intervention chosen for exactly this route.
  name=str(self.bank['object_name'][i]);prev=getattr(self,'prev',None)
  offset=[0.,0.,-60.] if variant=='A' else np.load('counterfactual/%d.npz'%i)['shifts'][0,2]
  self.variant=variant
  if not hasattr(self,'initial'):self.initial=cityb.geo.copy()
  cityb.geo[:]=self.initial.copy()
  self.posts=list(SITES)
  if name.startswith('v6_lamp_'):
   j=int(self.bank['site'][i])
   self.posts[j]=tuple(np.array(self.posts[j])+offset[:2])
   if variant=='A':self.posts.pop(j)
  else:
   idx=next(j for j,b in enumerate(cityb.geo) if b[-1]==name)
   b=cityb.geo[idx]
   if variant=='A':cityb.geo.pop(idx)
   else:cityb.geo[idx]=(b[0]+offset[0],b[1]+offset[1],*b[2:])
  from gz.msgs10.pose_v_pb2 import Pose_V
  pair=Pose_V()
  if prev and prev!=name:
   o=pair.pose.add(name=obsname(prev));o.orientation.w=1.;o.position.x=o.position.y=o.position.z=0.
  o=pair.pose.add(name=obsname(name));o.position.x,o.position.y,o.position.z=offset;o.orientation.w=1.
  self.request("/world/one_pillar/set_pose_vector",pair)
  self.prev=name
  self.advance()
class PDV(OfficialTracking,Paired):pass
if __name__=='__main__':
 m=sys.argv[1];section=sys.argv[2] if len(sys.argv)>2 else 'first'
 e=(Paired if m=='ppo' else PDV)(P('sim/pair-'+m+'-'+section).resolve(),'val')
 try:
  model=loadmodel(m,e)
  group=ids()[:4] if section=='first' else ids()[4:8]
  if m=='ppo' and section!='first':group=group[:2] if section=='second' else group[2:]
  for i in group:
   for v in ('A','B'):
    root=P('paired')/f'{m}-{v}';root.mkdir(exist_ok=True,parents=True)
    out=root/f'{i}.npz'
    if out.exists():continue
    e.place(i,v)
    trial(e,m,model,i,out,False)
 finally:e.close()
