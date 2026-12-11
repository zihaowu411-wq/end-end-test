import json
from pathlib import Path
from xml.etree import ElementTree as ET
from tracking_env import Pose
import multi_pillar_env

path=Path(__file__).with_name('side-camera-path.json')
poses=[Pose(x,y,yaw,3.0) for x,y,z,yaw in json.loads(path.read_text())]

class SideViewC2(multi_pillar_env.FreeFlightC2QuadTracking):
    def build_world(self,template,output,rtf):
        super().build_world(template,output,rtf)
        if self.record:
            tree=ET.parse(output)
            model=tree.find("./world/model[@name='overview']")
            first=poses[0]
            model.find('pose').text=f'{first.x} {first.y} {first.z} 0 0 {first.yaw}'
            camera=model.find('link/sensor/camera')
            camera.find('horizontal_fov').text='1.07'
            camera.find('image/width').text='960'
            camera.find('image/height').text='600'
            tree.write(output,encoding='utf-8',xml_declaration=True)

    def _teleport(self,start,target,*,pillars=()):
        if self.record:
            i=min(self.elapsed+int(not pillars),len(poses)-1)
            pillars=(*pillars,('overview',poses[i]))
        return super()._teleport(start,target,pillars=pillars)

multi_pillar_env.FreeFlightC2QuadTracking=SideViewC2

