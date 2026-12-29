from common import *
from geometry import gaps
from cityb import Pose
def obsname(n):return 'move_'+n
def vis(n):
 if n.startswith('v6_lamp_'):return n.replace('_collision','_visual')
 a,b=n.rsplit('_',1);return a+b
class CF(PP):
 def build_world(self,template,output,rtf):
  super().build_world(template,output,rtf)
  tree=ET.parse(output); w=tree.find('world');l=w.find(".//model[@name='city_block']/link[@name='streets']")
  self.dynamic=sorted(set(str(i) for i in self.bank['object_name']))
  for n in self.dynamic:
   m=ET.SubElement(w,'model',name=obsname(n));ET.SubElement(m,'static').text='true'
   link=ET.SubElement(m,'link',name='object')
   for tag,key in [('visual',vis(n)),('collision',n)]:
    a=l.find(f"{tag}[@name='{key}']");assert a is not None,(tag,key)
    l.remove(a);link.append(a)
  m=ET.SubElement(w,'model',name='patch')
  ET.SubElement(m,'static').text='true';ET.SubElement(m,'pose').text='0 0 -60 0 0 0'
  link=ET.SubElement(m,'link',name='variation')
  for x in range(-4,4):
   for y in range(-4,4):
    shade=('0.098 0.105 0.11' if (x+y)%2 else '0.038 0.045 0.05')+' 1'
    link.append(ET.fromstring(f'<visual name="tile_{x}_{y}"><pose>{x+.5} {y+.5} .002 0 0 0</pose><geometry><box><size>1 1 .002</size></box></geometry><material><ambient>{shade}</ambient><diffuse>{shade}</diffuse></material><cast_shadows>false</cast_shadows></visual>'))
  tree.write(output,encoding='utf-8',xml_declaration=True)
 def draw(self,n,q,offset,texture=False,end=False):
  # A pose change applies to the static model carrying both original mesh and contact box.
  p=Pose(q[0],q[1],q[3],q[2]);t=Pose(q[4],q[5],q[7],q[6])
  f=np.array([math.cos(p.yaw),math.sin(p.yaw)])
  a=np.array([p.x,p.y])+4*f
  moving=[(obsname(n),Pose(offset[0],offset[1],0,offset[2]))]
  moving.append(('patch',Pose(*a,0,0 if texture else -60)))
  self._teleport(p,t,pillars=moving)
  old=self.image_stamp
  p1,t1,hit=self.advance()
  assert self.image_stamp>old and self.image_stamp<=self.sim_stamp+8
  err=max(abs(toxyz(p1)-q[:3]).max(),abs(toxyz(t1)-q[4:7]).max())
  return self.observation(),err,hit
def test():
 e=CF(P('sim/cftry').resolve(),'val')
 try:
  i=74;t=np.load(f'results/ppo-C-val/{i}.npz')['trace'];q=t[-30]
  orig=np.memmap('rgb/val-74.dat',dtype='uint8',mode='r',shape=(len(t),3,224,224))[-30].astype(float)
  n=str(e.bank['object_name'][i])
  for d in [[0,0,0]]*3+[[0,0,-60]]*2+[[0,0,0]]*2+[[1,1,0]]*2:
   im,err,hit=e.draw(n,q,d)
   print(d,err,hit,abs(im-orig).mean(),abs(im-orig).max(),im.std())
 finally:e.close()
if __name__=='__main__':test()
