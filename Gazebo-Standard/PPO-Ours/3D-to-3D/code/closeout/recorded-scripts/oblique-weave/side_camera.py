import math
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from tracking_env import Pose
import multi_pillar_env

AZIMUTH = math.radians(135)
PITCH = math.radians(28)
CAMERA_YAW = AZIMUTH + math.pi
CAMERA_Z = 2.65 + 7.5 * math.tan(PITCH)
camera_points = json.loads(Path(__file__).with_name('camera-points.json').read_text())
poses = [Pose(x,y,CAMERA_YAW,CAMERA_Z) for x,y in camera_points]
sy,cy=math.sin(CAMERA_YAW/2),math.cos(CAMERA_YAW/2)
sp,cp=math.sin(PITCH/2),math.cos(PITCH/2)

class ObliqueC2Replay(multi_pillar_env.FreeFlightC2QuadTracking):
    def build_world(self,template,output,rtf):
        super().build_world(template,output,rtf)
        if self.record:
            tree=ET.parse(output)
            model=tree.find("./world/model[@name='overview']")
            first=poses[0]
            model.find('pose').text=f'{first.x} {first.y} {first.z} 0 {PITCH} {first.yaw}'
            camera=model.find('link/sensor/camera')
            camera.find('horizontal_fov').text='0.99'
            camera.find('image/width').text='800'
            camera.find('image/height').text='600'
            tree.write(output,encoding='utf-8',xml_declaration=True)

    def _teleport(self,start,target,*,pillars=()):
        if self.record:
            i=min(self.elapsed+int(not pillars),len(poses)-1)
            pillars=(*pillars,('overview',poses[i]))
        return super()._teleport(start,target,pillars=pillars)

    def request(self,service,message):
        if self.record and service.endswith('/set_pose_vector'):
            for pose in message.pose:
                if pose.name=='overview':
                    quat=pose.orientation
                    quat.x, quat.y, quat.z, quat.w = -sp*sy, sp*cy, cp*sy, cp*cy
                    break
        return super().request(service,message)

multi_pillar_env.FreeFlightC2QuadTracking=ObliqueC2Replay

