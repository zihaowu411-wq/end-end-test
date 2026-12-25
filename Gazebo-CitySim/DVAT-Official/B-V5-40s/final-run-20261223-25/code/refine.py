"""Refine the nine near-facade V4 holdouts by triangle-level boxes."""
import xml.etree.ElementTree as ET
import subprocess
from validate import *
sdf=ET.parse(P(os.environ['TDIR'])/'formal/sim-0/world.sdf')
v={e.get('name'):e for e in sdf.findall(".//model[@name='city_block']/link/visual")}
a=np.load(path/'test.npz')['poses']
q=a[:,:,[0,1,3]];b=world['visual'];names=world['visual_names']
r=check(q,b)
audit=[]
for i in np.where(r[:,0]<.93)[0]:
 near=[j for j in range(len(b)) if check(q[i:i+1],b[j:j+1])[0,0]<.93]
 new=[np.delete(b,near,axis=0)]
 for j in near:
  e=v[names[j]];g=e.find('geometry/mesh')
  x,y,z,_,_,yaw=np.fromstring(e.findtext('pose'),sep=' ')
  k=np.fromstring(g.findtext('scale','1 1 1'),sep=' ')
  p=g.findtext('uri').removeprefix('file://')
  tri=np.frombuffer(subprocess.check_output([str(tools/'triangles'),p]),np.float64).reshape(-1,3,3)
  u=np.cos(yaw);w=np.sin(yaw)
  m=tri*k@np.array([[u,w,0.],[-w,u,0.],[0.,0.,1.]])+[x,y,z]
  new.append(np.stack([m.min(1)-1e-6,m.max(1)+1e-6],axis=1))
 d,step,_=check(q[i:i+1],np.concatenate(new))[0]
 audit.append(dict(route=int(i),coarse_lower_m=r[i,0]-.43,triangle_lower_m=d-.43,step=int(step)))
print(audit)
(root/'checks/holdout_refined.json').write_text(json.dumps(audit,indent=2))
