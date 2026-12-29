from common import *
from collections import deque
from gz.msgs10.image_pb2 import Image
from tracking_env import stamp_ns
import copy
class Truth(PP):
 def build_world(self,template,output,rtf):
  super().build_world(template,output,rtf)
  tree=ET.parse(output)
  link=tree.find(".//model[@name='pursuer']/link[@name='chassis']")
  cam=copy.deepcopy(link.find("./sensor[@name='front_rgb']"))
  cam.set('type','depth_camera');cam.set('name','truth_depth')
  cam.find('topic').text='/truth/depth'
  cam.find('./camera/image/format').text='R_FLOAT32'
  cam.find('./camera/clip/near').text='.05'
  cam.find('./camera/clip/far').text='60'
  link.append(cam);tree.write(output,encoding='utf8',xml_declaration=True)
 def startlisten(self):
  self.dqueue=deque(maxlen=5)
  def decode(m):
   return stamp_ns(m.header.stamp),np.frombuffer(m.data,dtype='<f4').reshape(224,224)
  self._listen(Image,'/truth/depth',self.dqueue,decode)
 def capture(self,q):
  p=cityb.Pose(q[0],q[1],q[3],q[2]);t=cityb.Pose(q[4],q[5],q[7],q[6])
  self._teleport(p,t)
  p1,t1,hit=self.advance()
  with self.condition:
   if not self.condition.wait_for(lambda:self.dqueue and self.dqueue[-1][0]>=self.image_stamp,timeout=3):
    raise RuntimeError(('no depth',self.image_stamp,len(self.dqueue)))
   stamp,depth=self.dqueue[-1];assert abs(stamp-self.image_stamp)<=8
  assert max(abs(toxyz(p1)-q[:3]).max(),abs(toxyz(t1)-q[4:7]).max())<.002
  return depth,self.observation(),stamp
def main():
 out=P('depth');out.mkdir(exist_ok=True)
 e=Truth(P('sim/dep').resolve(),'val')
 try:
  e.startlisten();time.sleep(.5)
  order=ids()+[]
  for i in order:
   file=out/f'{i}.npz'
   if file.exists():continue
   t=np.load(f'results/ppo-C-val/{i}.npz')['trace']
   d=[];r=[];s=[]
   for h in [10,20,30,40]:
    depth,obs,stamp=e.capture(t[-h])
    d.append(depth);r.append(obs);s.append(stamp)
   d=np.array(d)
   assert np.isfinite(d).sum()>.05*d.size
   np.savez_compressed(file,depth=d,rgb=r,stamp=s,steps=[10,20,30,40])
   print(i,d.shape,np.isfinite(d).mean(),d.min(),flush=True)
 finally:e.close()
if __name__=='__main__':main()
