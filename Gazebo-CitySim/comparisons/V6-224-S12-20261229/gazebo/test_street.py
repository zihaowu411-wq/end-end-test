from test_jde import *
import re
os.environ["GZ_SIM_RESOURCE_PATH"]=str(ROOT/"preview/osrf")+":"+os.environ.get("GZ_SIM_RESOURCE_PATH","")
assets=ROOT/'preview'/'osrf'
source=ET.parse(ROOT/'preview/simple_city.world').find('world')
def model(n,code,X,Y,Z,yaw):
 d=assets/n
 for mesh in (d/'meshes').glob('*.[do][ab][ej]'):
  for jpg in (d/'materials/textures').glob('*'):
   t=mesh.parent/jpg.name
   if not t.exists():t.symlink_to(jpg)
 m=ET.parse(d/'model.sdf').find('model');m.set('name',n+str(code))
 if m.find('static') is None:ET.SubElement(m,'static').text='true'
 else:m.find('static').text='true'
 for elem in m.findall('.//visual'):
  old=elem.find('material')
  if old is not None:elem.remove(old)
  if n=='house_2':
   srcfile=d/'meshes/house_2.dae'
   newfile=d/'meshes/house_modern.dae'
   contents=srcfile.read_text().replace('<library_effects>', '<library_images><image id="housealbedo"><init_from>House_2_Diffuse.png</init_from></image></library_images><library_effects>')
   contents=contents.replace('<profile_COMMON>', '<profile_COMMON><newparam sid="hsurf"><surface type="2D"><init_from>housealbedo</init_from></surface></newparam><newparam sid="hsamp"><sampler2D><source>hsurf</source></sampler2D></newparam>')
   contents=re.sub(r'<diffuse>.*?</diffuse>','<diffuse><texture texture="hsamp" texcoord="CHANNEL1"/></diffuse>',contents,flags=re.S)
   newfile.write_text(contents)
   elem.find('geometry/mesh/uri').text='model://house_2/meshes/house_modern.dae'
 for u in m.iter('uri'):
  assert u.text.startswith('model://')
  u.text='file://'+str(assets/u.text[8:])
 for plug in list(m.iter('plugin')):raise ValueError(n)
 if m.find('pose') is not None:m.remove(m.find('pose'))
 ET.SubElement(m,'pose').text=f'{X} {Y} {Z} 0 0 {yaw}'
 return m
def road(x,y,z,l,b,h,color,collide):
 global ctr
 ctr+=1
 box=f'<geometry><box><size>{l} {b} {h}</size></box></geometry>'
 material='<material><ambient>'+color+' 1</ambient><diffuse>'+color+' 1</diffuse><specular>0.02 0.02 0.02 1</specular></material>'
 col=f'<collision name="c">{box}</collision>' if collide else ''
 return ET.fromstring(f'<model name="street{ctr}"><static>true</static><pose>{x} {y} {z} 0 0 0</pose><link name="base"><visual name="v">{box}{material}<cast_shadows>false</cast_shadows></visual>{col}</link></model>')
ctr=0
class Block(City):
 def build_world(self,template,output,rtf):
  FreeFlightQuadTracking.build_world(self,template,output,rtf)
  tree=ET.parse(output);w=tree.find('world')
  for obj in list(w):
   if obj.get('name')=='floor':w.remove(obj)
  light=w.find('light');light.find('cast_shadows').text='true'
  light.find('direction').text='0.45 0.5 -1'
  w.find('scene/ambient').text='0.59 0.6 0.64 1'
  w.append(road(0,0,-.06,150,150,.12,'0.068 0.075 0.080',True))
  for x,l in [(-30,22.6),(15,52.6)]:
   for y in [-22.5,22.5]:
    w.append(road(x,y,.073,l,36.6,.146,'0.39 0.39 0.37',True))
    w.append(road(x,y,.147,l-4,32,.002,'0.17 0.28 0.12',False))
  for ax in range(-41,42,4):
   if abs(ax+15)<5:continue
   w.append(road(ax,0,.007,2.1,.12,.01,'0.94 0.76 0.35',False))
  for ay in range(-39,40,4):
   if abs(ay)<5:continue
   w.append(road(-15,ay,.007,.12,2.1,.01,'0.94 0.76 0.35',False))
  for i,m in enumerate(source.findall('include')):
   n=m.findtext('uri')[8:]
   if not (assets/n/'model.sdf').exists() or not m.findtext('pose'):continue
   x,y,z,_,_,a=map(float,m.findtext('pose').split())
   if abs(x)>41.3 or abs(y)>43 or n=='grocery_store':continue
   w.append(model(n,i,x,y,0.01 if n in ('hatchback','pickup','lamp_post') else .148,a))
  # Additional static set dressing in the spaces left by Classic-only assets.
  for j,(n,x,y,angle) in enumerate([
   ('apartment',29,24,pi/2),('post_office',32,-12,0),('law_office',25,9.36,0),
   ('salon',32.3,9.36,0),('thrift_shop',15,-9.36,pi),('law_office',22.1,-9.36,pi),
   ('lamp_post',-9,3.7,0),('lamp_post',-21,-3.7,pi),
   ('hatchback',10,-2.9,0),('pickup',22,2.9,pi),('hatchback',-29,2.9,pi),
   ('apartment',-30,30,0),('apartment',-31,-28,pi),
   ('apartment',57,-10,pi/2),('apartment',58,17,pi/2),('apartment',-54,7,-pi/2),
   ('apartment',-5,54,0),('apartment',-32,54,0),('apartment',-23,-54,pi),
   ('lamp_post',-11.3,13,pi/2),('lamp_post',-18.7,25,-pi/2)
  ]):
   w.append(model(n,j+2000,x,y,.01 if n in ('lamp_post','pickup','hatchback') else .148,angle))
  tree.write(output,encoding='utf-8',xml_declaration=True)
def positions():
 for x,y,h in [(-17,0,0),(-11,0,0),(-8,1,0),(-3,1,0),(4,0,0),(17,1,180),(22,0,180),(12,0,140),(7,-1,85),(-2,-1,70),(-11,0,26),(-14,-7,75),(-15,3,90),(-15,8,90),(-15,19,270),(-15,8,270),(-14,6,0),(-12,4,0),(-8,4,0),(-23,0,180),(-35,1,0),(-13,0,180),(-25,2,322),(-20,-1,200)]:
  yield x,y,math.radians(h),3.
if __name__=='__main__':show(os.getenv('LABEL','block'),Block,list(positions()))

