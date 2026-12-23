"""Capture a nadir map from the actual Gazebo scene. The preview camera is not part of training."""
from parity_city import CityVisualParity,S,ROOT
from xml.etree import ElementTree as ET
from PIL import Image
import math
class Overview(CityVisualParity):
 def build_world(self,template,output,rtf):
  super().build_world(template,output,rtf)
  tree=ET.parse(output)
  mount=tree.find(".//model[@name='overview']")
  mount.find('pose').text="0 0 640 0 1.5707963267948966 1.5707963267948966"
  cam=mount.find('link/sensor/camera')
  cam.find('horizontal_fov').text=str(2*math.atan(52/640))
  cam.find('image/height').text=cam.find('image/width').text="3072"
  cam.find('clip/near').text='1'
  cam.find('clip/far').text='810'
  for i,n in enumerate(['target','pursuer']):
   tree.find(f".//model[@name='{n}']/pose").text=f"{58+4*i} 0 3 0 0 0"
  tree.write(output,encoding='utf-8',xml_declaration=True)
e=Overview(S.parent/'one_pillar.sdf',ROOT/'checks/map-sim',stage='B',record=True,rtf=20,tracking_reward='safe-effective-tracking',target_gap_m=2.,camera_resolution=(224,224),split='train')
try:
 e.advance()
 px=e.overhead_frame
 print(px.shape,px.min(),px.max(),px.std())
 Image.fromarray(px).save(ROOT/'plots/citysim_gazebo.png')
finally:e.close()
