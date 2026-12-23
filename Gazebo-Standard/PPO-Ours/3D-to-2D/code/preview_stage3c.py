"""Export measured 3C ground routes and Gazebo inspection cameras. No policy is loaded."""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from corridors import STAGE_3C_RGB, SECONDS
from ground_tracking_env import (GroundVehicleTracking, rear_start, PHYSICS_STEPS)
from preview_stage import camera_picture
from scene import DT


class InspectionCamera(GroundVehicleTracking):
    def build_world(self, template, output, rtf):
        super().build_world(template, output, rtf)
        xml=ET.parse(output)
        lens=xml.find("world/model[@name='overview']/link/sensor/camera")
        for field,val in [('image/width',1280),('image/height',800),('clip/far',140)]:
            lens.find(field).text=str(val)
        xml.write(output,encoding='utf-8',xml_declaration=True)


def box(b):
    return [float(x) for x in (b.x,b.y,b.width,b.length,b.yaw,b.base_z,b.height)]


def view(env, frame, t, side):
    # Set both models on a reference pose to inspect geometry, independent of PPO.
    target=env.target_pose(frame)
    start=rear_start(target,env.nominal_lead_m,env.spawn_z,0.,0.)
    env._teleport(start,target,use_pose_altitude=True)
    env.advance(4*PHYSICS_STEPS)
    car=np.array([target.x,target.y])
    direction=t.line[-1]-car
    yaw=math.atan2(direction[1],direction[0])+math.radians(side*57)
    pitch=math.radians(50)
    look=np.array([math.cos(yaw),math.sin(yaw)])
    right=np.array([look[1],-look[0]])
    pts=np.vstack([t.line,car])
    ctr=((pts@look).min()+(pts@look).max())*.5*look + ((pts@right).min()+(pts@right).max())*.5*right
    reach=max(5.9, (np.ptp(pts@right)+2.40)/1.12, (np.ptp(pts@look)*math.sin(pitch)+2.3)/.68)
    camera=(*(ctr-look*reach*math.cos(pitch)),.5+reach*math.sin(pitch))
    return camera_picture(env, camera, (*ctr,.5))


def export(env,out,seed):
    obs,info=env.reset(seed=seed)
    assert env.duration==round(SECONDS[STAGE_3C_RGB]/DT) and not info['failed']
    r=env.route
    out.mkdir(parents=True,exist_ok=False)
    top,_=camera_picture(env,(0.,0.,49.),(0.,.001,0.))
    top.save(out/'overview.png')
    data=dict(stage=STAGE_3C_RGB,seed=seed,dt=DT,arena=env.arena_size,xy=r.xy.tolist(),
              yaw=r.yaw.tolist(),solids=[box(s) for s in r.solids],
              detours=r.detours,loops=r.loops,portals=[],minimum_clearance_m=r.minimum_clearance,
              capture='Gazebo inspection poses before each entrance, no policy')
    for i,t in enumerate(r.tunnels):
        frames=np.flatnonzero(t.membership(r.xy))
        meta=dict(slot=i,kind=t.kind,mode=r.tunnel_modes[i],length=t.width,line=t.line.tolist(),
                  geometry=[box(b) for b in t.components()],turns=np.degrees(t.turns).tolist())
        if len(frames):
            first,last=map(int,frames[[0,-1]])
            frame=int(np.argmin(abs(np.linalg.norm(r.xy[:first]-t.line[0],axis=1)-1.17)+
                                np.where(np.arange(first)<first-48,100.,0.)))
            meta.update(entry=first,exit=last+1,inspection_frame=frame)
            for sign in (1,-1):
                exterior,onboard=view(env,frame,t,sign)
                exterior.save(out/f'gate-{i}-{sign}.png')
                if sign==1:onboard.save(out/f'rgb-{i}.png')
        data['portals'].append(meta)
    (out/'layout.json').write_text(json.dumps(data,indent=1,default=float))
    print('exported',seed,len(data['solids']),len(data['portals']),r.tunnel_modes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[276,304,349,595])
    args=p.parse_args()
    env=InspectionCamera(args.output/'simulation',stage=STAGE_3C_RGB,record=True)
    try:
        for seed in args.seeds:
            export(env,args.output/str(seed),seed)
    finally:
        env.close()

