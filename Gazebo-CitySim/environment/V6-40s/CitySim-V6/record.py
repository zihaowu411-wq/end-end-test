"""Reproduce one measured collision from its actions and capture both Gazebo cameras."""
import math,sys,json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from v6 import CityV6,ROOT,REWARD_ID

W,Y=1024,576
pitch=math.radians(62)
hfov=math.radians(67)
class Filmed(CityV6):
    def build_world(self,template,output,rtf):
        self.record=True
        super().build_world(template,output,rtf)
        tree=ET.parse(output)
        model=tree.find("world/model[@name='overview']")
        model.find("static").text="false"
        link=model.find("link")
        ET.SubElement(link,"gravity").text="false"
        ET.SubElement(link,"kinematic").text="true"
        cam=link.find("sensor/camera")
        cam.find("horizontal_fov").text=str(hfov)
        cam.find("image/width").text=str(W)
        cam.find("image/height").text=str(Y)
        model.find("pose").text="0 0 8 0 1.1 0"
        tree.write(output,encoding="utf-8",xml_declaration=True)

    def request(self,service,msg):
        if service.endswith("/set_pose_vector"):
            target=next(q for q in msg.pose if q.name=="target").position
            p=next(q for q in msg.pose if q.name=="pursuer").position
            yaw=self.bank["starts"][self.active_id,2]+self.bank["params"][self.active_id,2]*math.pi/2
            q=msg.pose.add(name="overview")
            r=4.45
            q.position.x=(target.x+p.x)/2-r*math.cos(pitch)*math.cos(yaw)
            q.position.y=(target.y+p.y)/2-r*math.cos(pitch)*math.sin(yaw)
            q.position.z=(target.z+p.z)/2+r*math.sin(pitch)
            q.orientation.x=-math.sin(yaw/2)*math.sin(pitch/2)
            q.orientation.y=math.cos(yaw/2)*math.sin(pitch/2)
            q.orientation.z=math.sin(yaw/2)*math.cos(pitch/2)
            q.orientation.w=math.cos(yaw/2)*math.cos(pitch/2)
        return super().request(service,msg)


class Capture:
    def __init__(self,env,i,folder,model):
        self.env=env
        self.dest=folder/f"v{i}"
        self.dest.mkdir(parents=True,exist_ok=False)
        self.ts=[]
        self.front=open(self.dest/"front.rgb","wb")
        self.ext=open(self.dest/"outside.rgb","wb")
        self.info=dict(id=i,fps=20,model=model)
    def frame(self,ob):
        e=self.env
        with e.condition:
            tf=e.image_stamp
            to=min(e.overhead,key=lambda q:abs(q[0]-tf))[0]
        assert abs(tf-to)<=8
        assert not self.ts or abs(tf-self.ts[-1][0]-50_000_000)<=8
        self.ts.append([tf,to])
        assert e.overhead_frame.shape==(Y,W,3) and ob.shape==(3,144,256)
        self.front.write(ob.transpose(1,2,0).tobytes())
        self.ext.write(e.overhead_frame.tobytes())
    def finish(self,d):
        self.front.close()
        self.ext.close()
        assert len(self.ts)==d["steps"]
        self.info.update(frames=len(self.ts),max_camera_delta_ns=int(np.max(np.abs(np.diff(np.asarray(self.ts),axis=1)))),
             **{k:d[k] for k in ("labels","turn","mode","center","half","corner","object_name","focus_hit","collision","success","bank")})
        (self.dest/"video.json").write_text(json.dumps(self.info,indent=2))
