from city import *
import copy
r=ROOT/'preview'/'jde'
out=ROOT/'preview'/'sample'
out.mkdir(exist_ok=True)
class Trial(City):
 def build_world(self,template,output,rtf):
  FreeFlightQuadTracking.build_world(self,template,output,rtf)
  tree=ET.parse(output);w=tree.find('world')
  for obj in list(w):
   if obj.tag in ['light','scene'] or obj.get('name')=='floor':w.remove(obj)
  other=ET.parse(r/'Scenes/drone_cat_mouse_city.world').find('world')
  for obj in other:
   if obj.tag in ['light','scene','model']:w.append(obj)
  model=ET.parse(r/'my_city_v3/model.sdf').find('model')
  for uri in model.iter('uri'):
   assert uri.text=='model://my_city_v3/meshes/city.glb'
   uri.text='file://'+str(r/'my_city_v3/meshes/city.glb')
  w.append(model)
  tree.write(output,encoding='utf-8',xml_declaration=True)
def views():
 for x,y,yaw in [(-14,0,pi),(-18,0,pi),(-21,2.9,pi),(-23,3,pi),(-27,-3,pi),(-36,-3,pi/2),(-29.7,-11,pi/2),(-36.3,-12,pi/2),(-43,-8,pi/2),(-33,-9.9,0),(-31,-3.3,0),(-31,9.9,pi),(-42,3.3,0),(-40,3.3,0),(-19,-1,0),(-10,0,0),(0,0,0),(14,0,0),(25,0,0),(31,3,0)]:
  yield x,y,yaw,3
 yield -5,2,pi,6
def show(name,trial,points):
 width=int(os.getenv('PREVIEW_W','256'));height=width*9//16
 e=trial(S.parent/'one_pillar.sdf',out/(name+'-sim'),stage='B',rtf=30,tracking_reward='safe-effective-tracking',target_gap_m=2.,camera_resolution=(width,height))
 try:
  for i,(x,y,yaw,z) in enumerate(points):
   p=Pose(x,y,yaw,z);t=Pose(x+2*cos(yaw),y+2*sin(yaw),yaw,z)
   e._teleport(p,t);e.advance(100);e._teleport(p,t);a,b,hit=e.advance(100)
   fr=e.front_frame.copy();Image.fromarray(fr).save(out/('%s-%02d.png'%(name,i)))
   print(i,x,y,round(yaw,2),z,hit,round(fr.std(),2),round(a.z,2),flush=True)
 finally:e.close()
if __name__=='__main__':show('jde',Trial,list(views()))

