import xml.etree.ElementTree as ET,os,subprocess,json,hashlib,numpy as np, itertools,csv,math
from pathlib import Path as P
z=P(__file__).resolve().parent
V=P(os.environ['V4'])
sdf=P(os.environ['TDIR'])/'formal/sim-0/world.sdf'
world=ET.parse(sdf)
target=world.find('.//model[@name="target"]')
city=world.find('.//model[@name="city_block"]')
paths=sorted({q.text.removeprefix("file://") for q in world.findall('.//visual/geometry/mesh/uri')})
r=subprocess.run([str(z/'mesh_bounds'),*paths],capture_output=True,text=True,check=True)
data=[np.fromstring(t[4:],sep=' ').reshape(2,3) for t in r.stdout.splitlines() if t.startswith('BOX ')]
assert len(paths)==len(data)
mesh=dict(zip(paths,data))
for p,b in mesh.items():print(P(p).name,b.reshape(-1).round(5))
def triangles(p):
 a=np.frombuffer(subprocess.check_output([str(z/'triangles'),p]),np.float64).reshape(-1,3,3)
 assert np.all(a>=mesh[p][0]-1e-6) and np.all(a<=mesh[p][1]+1e-6)
 return a
lamp=next(p for p in mesh if 'lamp_post.dae' in p)
tri=triangles(lamp)
print('lamp triangles',len(tri))
def xyz(s):
 return np.fromstring(s,sep=" ")
def pose(e):
 a=xyz(e.findtext('pose','0 0 0 0 0 0'))
 assert len(a)==6 and not np.any(a[3:5])
 return a[:3],a[5]
def meshbox(v):
 m=v.find('geometry/mesh')
 f=m.findtext('uri').removeprefix("file://")
 k=xyz(m.findtext('scale','1 1 1'))
 if f==lamp:
  groups=tri[:,:,2].min(1)<2.
  return [(tr.min((0,1))*k,tr.max((0,1))*k) for tr in (tri[groups],tri[~groups])]
 return [tuple(mesh[f]*k)]
def bounds(v):
 typ=v.find('geometry')[0].tag
 if typ=='mesh':return meshbox(v)
 if typ=='box':half=xyz(v.findtext('geometry/box/size'))/2
 elif typ=='cylinder':
  r=float(v.findtext('geometry/cylinder/radius'))
  half=np.array([r,r,float(v.findtext('geometry/cylinder/length'))/2])
 else:raise ValueError(typ)
 return [(-half,half)]
def corners(b):
 return np.array(list(itertools.product(*np.array(b).T)))
assert {m.get('name') for m in world.findall('.//model')}=={'target','pursuer','city_block'}
assert city.findtext('static')=='true' and city.find('pose') is None
cc=city.find('link')
assert len(city.findall('link'))==1 and cc.find('pose') is None
def obstructions(kind):
 boxes=[]; names=[]
 for v in cc.findall(kind):
  t,a=pose(v)
  R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
  for b in bounds(v):
   p=corners(b)@R.T+t
   boxes.append([p.min(0)-1e-6,p.max(0)+1e-6]);names.append(v.get('name'))
 return np.array(boxes),names
def radius(kind):
 rr=[]
 for l in target.findall('link'):
  p,a=pose(l)
  assert a==0
  for v in l.findall(kind):
   t,b=pose(v)
   assert b==0
   for lo,hi in bounds(v):
    d=np.maximum(abs(lo+t),abs(hi+t))
    if v.find('geometry/cylinder') is not None:
     r=float(v.findtext('geometry/cylinder/radius'))
     assert not np.any(t)
    else:r=np.linalg.norm(d[:2])
    rr.append(float(np.hypot(np.linalg.norm(p[:2])+r,abs(p[2])+d[2])))
 return max(rr)
ob={k:obstructions(k) for k in ['collision','visual']}
radii={k:radius(k) for k in ob}
print('Radii',radii,'obstacles',[(k,len(v[0])) for k,v in ob.items()],flush=True)
assert max(radii.values())<.4
# Certified conservative lower bounds using nearest time sample and sphere covering all yaw orientations.
# max displacement within a half step is under 0.030 m for speed .95 m/s horizontally and 1.1*(2*pi/10) m/s vertically.
R=.40
pad=.030

np.savez(z/'city.npz',**{k:v[0] for k,v in ob.items()},**{k+'_names':v[1] for k,v in ob.items()})
(z/'geometry.json').write_text(json.dumps(dict(world_sha256=hashlib.sha256(sdf.read_bytes()).hexdigest(),radii=radii,mesh_hashes={P(p).name:hashlib.sha256(P(p).read_bytes()).hexdigest() for p in paths}),indent=2))
