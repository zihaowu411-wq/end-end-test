from city import *
import city,copy
from tracking_env import stamp_ns
from test_street import model,road,assets
from collections import Counter
folder=ROOT/'urban'
folder.mkdir(exist_ok=True)
city.geo.clear()
static=[]
def box(n,x,y,z,a,w,d,h):
 geo.append((x,y,z,cos(a),sin(a),w/2,d/2,h/2,n))
 return ET.fromstring(f'<collision name="{n}"><pose>{x} {y} {z} 0 0 {a}</pose><geometry><box><size>{w} {d} {h}</size></box></geometry></collision>')
body=ET.fromstring('<model name="city_block"><static>true</static><link name="streets"/></model>')
link=body.find('link')
def pose(v,x,y,z,a):
 p=v.find('pose')
 if p is None:p=ET.SubElement(v,'pose')
 p.text=f'{x} {y} {z} 0 0 {a}'
def add(n,x,y,a,z,w=0,d=0,ht=1):
 m=model(n,len(geo),x,y,z,a)
 b=m.find('link');v=b.find('visual');v.set('name',n+str(len(geo)))
 q=v.find('geometry/mesh');scale=q.find('scale')
 if scale is None:scale=ET.SubElement(q,'scale');scale.text='1 1 1'
 sx,sy,sz=map(float,scale.text.split())
 xx,yy,zz,_,_,yaw=map(float,v.findtext('pose','0 0 0 0 0 0').split())
 code=n+'_'+str(len(geo))
 if w:
  W,D,H=map(float,b.findtext('collision/geometry/box/size').split())
  sx*=w/W;sy*=d/D;sz*=ht;xx*=w/W;yy*=d/D
  link.append(box(code,x,y,z+H*ht/2,a,w,d,H*ht))
 elif n=='hatchback':
  link.append(box(code,x+.34*cos(a),y+.34*sin(a),.79,a,4.01,2.14,1.58))
 elif n=='lamp_post':
  link.append(box(code,x,y,3.62,a,.34,.34,7.24))
 scale.text=f'{sx} {sy} {sz}'
 pose(v,x+xx*cos(a)-yy*sin(a),y+xx*sin(a)+yy*cos(a),z+zz,a+yaw)
 link.append(v)
def street(x,y,z,w,d,h,color,collide):
 m=road(x,y,z,w,d,h,color,collide)
 for item in list(m.find('link')):
  item.set('name',m.get('name')+item.tag)
  pose(item,x,y,z,0);link.append(item)
street(0,0,-.06,145,145,.12,'0.068 0.075 0.080',True)
rng=np.random.default_rng(57802)
for i in range(-2,2):
 for j in range(-2,2):
  X=(i+.5)*23.5;Y=(j+.5)*23.5
  street(X,Y,.071,17.8,17.8,.142,'0.4 0.4 0.38',True)
  ang=((i+j)%2)*pi/2
  def at(x,y):return X+x*cos(ang)-y*sin(ang),Y+x*sin(ang)+y*cos(ang)
  for side in [-1,1]:
   for ix in [-1,1]:
    x,y=at(ix*4,side*5.4)
    add(rng.choice(['salon','thrift_shop','law_office']),x,y,ang+(pi if side==1 else 0),.142,8,5.2,rng.uniform(.83,1.28))
   x,y=at(side*5.4,0)
   add(rng.choice(['salon','thrift_shop','law_office']),x,y,ang+side*pi/2,.142,5.6,5.2,rng.uniform(.89,1.22))
  x,y=at(0,8.58);add('lamp_post',x,y,ang,.14)
  x,y=at(-4.5,-9.02);add('hatchback',x,y,ang,.025)
for j in range(-2,3):
 for x in np.arange(-44,45,4):
  if abs((x+11.75)%23.5-11.75)<4.6:continue
  street(x,j*23.5,.006,2.15,.117,.01,'0.94 0.76 0.35',False)
  street(j*23.5,x,.006,.117,2.15,.01,'0.94 0.76 0.35',False)
static.append(body)
class Urban(City):
 def build_world(self,template,output,rtf):
  FreeFlightQuadTracking.build_world(self,template,output,rtf)
  tree=ET.parse(output);w=tree.find('world')
  for ob in list(w):
   if ob.get('name')=='floor':w.remove(ob)
  w.find('light/cast_shadows').text='true'
  w.find('light/direction').text='0.45 0.5 -1'
  w.find('scene/ambient').text='0.59 0.6 0.64 1'
  for ob in static:w.append(ob)
  tree.write(output,encoding='utf-8',xml_declaration=True)
 def _contact(self,msg):
  for c in msg.contact:
   self.labels.append((stamp_ns(msg.header.stamp),c.collision1.name,c.collision2.name))
  return super()._contact(msg)
 def __init__(self,*a,**kw):
  self.labels=[]
  super().__init__(*a,**kw)
def make(out):
 return Urban(S.parent/'one_pillar.sdf',out,stage='B',rtf=30,tracking_reward='safe-effective-tracking',target_gap_m=2.,camera_resolution=(256,144))
if __name__=='__main__':
 print('assets',len(geo),Counter(x[-1].rsplit('_',1)[0] for x in geo))
 (folder/'boxes.json').write_text(json.dumps(geo))
 e=make(folder/'check')
 try:
  for k,(x,y,yaw) in enumerate([(-7.,0,0),(0,0,0),(9,0,0),(0,-5,pi/2),(-2.,0,.7),(0,11,pi/2),(-1.,5,pi/2),(12,0,pi/2),(0,0,pi/4)]):
   p,t=e.start(Pose(x,y,yaw,3),Pose(x+2*cos(yaw),y+2*sin(yaw),yaw,3))
   assert not blocked(p,t)
   Image.fromarray(e.front_frame).save(folder/('look%d.png'%k))
  p=Pose(11.75,0,pi/2,3);t=Pose(11.75,23.5,0,3)
  e.start(p,t);print('occlusion',blocked(p,t));assert blocked(p,t)
  Image.fromarray(e.front_frame).save(folder/'hidden.png')
  p=Pose(8,3.68,pi/2,3);e._teleport(p,t);a,b,hit=e.advance();print('contact',hit,e.labels[-1:]);assert hit
 finally:e.close()

