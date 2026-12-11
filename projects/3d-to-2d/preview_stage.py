"""Render the two Gazebo scenes and check the motion and tunnel geometry."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ground_tracking_env import GroundVehicleTracking, ground_tracking_reward
from run_ground import new_model
from scene import ARENA_SIZE_M, DRONE_ALTITUDE_M, DRONE_HORIZONTAL_SPEED_MPS, DT, NOMINAL_LEAD_M
from tracking_env import PHYSICS_STEPS, Pose, Pose_V


def external_picture(env, info):
    focus_x = (info["x"] + info["target_x"]) / 2 + .54
    focus_y = (info["y"] + info["target_y"]) / 2
    focus_z = 1.45
    side = 1 if env.task_stage == 2 and info["target_y"] > 0 else -1
    position = (focus_x-5.3,focus_y+side*6.0,6.20)
    dx,dy,dz=focus_x-position[0],focus_y-position[1],focus_z-position[2]
    yaw=math.atan2(dy,dx)
    pitch=math.atan2(-dz, math.hypot(dx,dy))
    sy,cy=math.sin(yaw/2),math.cos(yaw/2)
    sp,cp=math.sin(pitch/2),math.cos(pitch/2)
    packet=Pose_V()
    pose=packet.pose.add(name="overview")
    pose.position.x,pose.position.y,pose.position.z=position
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=-sp*sy,sp*cy,cp*sy,cp*cy
    env.request("/world/one_pillar/set_pose_vector",packet)
    env.advance(2*PHYSICS_STEPS)
    return Image.fromarray(env.overhead_frame).copy(),Image.fromarray(env.front_frame).copy()


def render_card(env, info, views, destination):
    heading=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",36)
    section=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",18)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",17)
    canvas=Image.new("RGB",(1600,825),"#edf3f4")
    d=ImageDraw.Draw(canvas)
    stage=env.task_stage
    title={1:"Stage 1  |  Open-field tracking",2:"Stage 2  |  Solid blocks and ground tunnels"}[stage]
    d.text((26,17),title,font=heading,fill="#172e38")
    d.text((28,65), "Blue X3 at 3.20 m   /   Red ground vehicle   /   Onboard camera pitched down 55 degrees",
           font=small,fill="#395965")
    d.text((29,101),"Gazebo scene",font=section,fill="#172e38")
    d.text((1050,101),"Onboard RGB",font=section,fill="#172e38")
    canvas.paste(views[0],(27,129))
    canvas.paste(views[1].resize((521,293),getattr(Image, "Resampling", Image).BILINEAR),(1050,129))
    d=ImageDraw.Draw(canvas)
    d.text((1050,448),"Ground layout and target route",font=section,fill="#172e38")
    left,top,right,bottom=1066,482,1553,777
    d.rounded_rectangle((1050,477,1571,799),radius=8,fill="#e0eae8")
    lim_x,lim_y=ARENA_SIZE_M[0]/2,ARENA_SIZE_M[1]/2
    def coord(x,y):
        return (left+(right-left)*(x+lim_x)/(2*lim_x),
                bottom-(bottom-top)*(y+lim_y)/(2*lim_y))
    def box(x,y,wx,wy):
        return (*coord(x-wx/2,y+wy/2),*coord(x+wx/2,y-wy/2))
    if stage==2:
        for obstacle in env.solids:
            d.rectangle(box(obstacle.x,obstacle.y,obstacle.width,obstacle.length),
                        fill="#6b8290",outline="#446371")
        for tunnel in env.tunnels:
            d.rectangle(box(tunnel.x,tunnel.y,tunnel.width,tunnel.outer_span),
                        outline="#81552e",width=3)
    d.line([coord(*p) for p in env.route.xy],fill="#ba594d",width=3)
    for cx,cy,color in ((info["x"],info["y"],"#235caa"),(info["target_x"],info["target_y"],"#d52e23")):
        x,y=coord(cx,cy)
        d.ellipse((x-6,y-6,x+6,y+6),fill=color,outline="#fff",width=2)
    if stage==2:
        d.text((1068,773),"Gray: solid   Brown outline: tunnel",font=small,fill="#243f4a")
    else:
        d.text((1068,773),"Red line: target route",font=small,fill="#243f4a")
    canvas.save(destination)


def check_motion_and_capture(stage, seed, output):
    env=GroundVehicleTracking(output/f"stage-{stage}-sim",stage,record=True)
    try:
        obs,start=env.reset(seed=seed)
        assert obs.shape==(3,144,256) and obs.dtype==np.uint8
        assert env.action_space.shape==(2,)
        assert env.observation_space.contains(obs)
        if stage==1:
            model=new_model(env,device="cpu",rollout_steps=64)
            action,_=model.predict(obs,deterministic=True)
            assert action.shape==(2,)
            del model
        action=np.array([.28,-.37],dtype=np.float32)
        _,_,terminated,_,info=env.step(action)
        assert not terminated
        assert np.allclose([info["x"]-start["x"],info["y"]-start["y"]],
                           action*DRONE_HORIZONTAL_SPEED_MPS*DT,atol=1e-4)
        _,info=env.reset(seed=seed)
        if stage == 1:
            capture_x = -4.0
        else:
            through = [t for t, mode in zip(env.tunnels, env.route.tunnel_modes) if mode == "through"]
            first = through[0] if through else env.tunnels[0]
            capture_x = first.x - first.width / 2 - .90
        capture_index=int(np.argmin(abs(env.route.xy[:,0]-capture_x)))
        occluded_inside=visible_after_tunnel=inside=0
        visited_tunnels=set()
        after=False
        image_written=False
        error_sum=0.0
        max_height_error=0.0
        min_vertical_clearance=math.inf
        for index in range(env.duration):
            target=env.target_pose(index+1)
            x=target.x-.11*math.cos(target.yaw)-NOMINAL_LEAD_M
            y=target.y-.11*math.sin(target.yaw)
            desired=np.array([x-info["x"],y-info["y"]])/(DT*DRONE_HORIZONTAL_SPEED_MPS)
            desired/=max(1.,float(np.linalg.norm(desired)))
            _,reward,terminated,truncated,info=env.step(desired)
            assert not terminated,(stage,index,info)
            assert truncated==(index+1==env.duration)
            assert reward==ground_tracking_reward(info["tracking_error_m"],info["visible"])
            error_sum+=info["tracking_error_m"]
            max_height_error=max(max_height_error,abs(info["z"]-DRONE_ALTITUDE_M))
            min_vertical_clearance=min(min_vertical_clearance,info["obstacle_clearance_vertical_m"])
            if info["target_in_tunnel"]:
                inside+=1
                visited_tunnels.update(i for i,tunnel in enumerate(env.tunnels)
                                       if tunnel.contains_ground_center(info["target_x"], info["target_y"]))
                occluded_inside+=info["occluded"]
                after=True
            if after and not info["target_in_tunnel"] and info["visible"]:
                visible_after_tunnel+=1
            if index+1==capture_index:
                exterior, onboard=external_picture(env,info)
                rgb=np.asarray(onboard,dtype=np.int16)
                red=(rgb[:,:,0]>100)&(rgb[:,:,0]>1.75*rgb[:,:,1])&(rgb[:,:,0]>1.65*rgb[:,:,2])
                assert int(red.sum())>50 and info["visible"],(int(red.sum()),info)
                render_card(env,info,(exterior,onboard),output/f"stage-{stage}.png")
                image_written=True
                red_pixels=int(red.sum())
        assert image_written
        clearance=env.route.minimum_clearance
        assert max_height_error<1e-4
        if stage==2:
            assert visited_tunnels == {i for i, mode in enumerate(env.route.tunnel_modes) if mode == "through"}
            if "through" in env.route.tunnel_modes:
                assert inside and occluded_inside and visible_after_tunnel
            else:
                assert inside == 0
            assert clearance >= .12
            env.reset(seed=seed)
            block = env.solids[0]
            start = Pose(block.x - block.width / 2 - .65, block.y, 0., DRONE_ALTITUDE_M)
            env._teleport(start, env.target_pose(0), use_pose_altitude=True)
            env.advance(3 * PHYSICS_STEPS)
            count = math.ceil((block.width + 1.3) / (DRONE_HORIZONTAL_SPEED_MPS * DT))
            for _ in range(count):
                _, _, ended, _, over = env.step([1., 0.])
                assert not ended and not over["collision"] and over["obstacle_clearance_vertical_m"] > 1.79
            assert over["x"] > block.x + block.width / 2
        return dict(stage=stage,seed=seed,steps=env.duration,altitude_max_error=max_height_error,
                    min_vertical_clearance=min_vertical_clearance,target_minimum_ground_clearance=clearance,
                    tunnel_steps=inside,tunnel_occlusion_steps=occluded_inside,
                    visible_steps_after_tunnel=visible_after_tunnel,
                    mean_error=error_sum/env.duration,red_pixels_in_preview=red_pixels,
                    tunnel_modes=list(env.route.tunnel_modes), visited_tunnels=sorted(visited_tunnels))
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",type=int,choices=(1,2),required=True)
    p.add_argument("--seed",type=int,default=17)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    assert ground_tracking_reward(0,True)==1
    assert ground_tracking_reward(.7,True)>ground_tracking_reward(.701,True)
    assert ground_tracking_reward(.5,False)>ground_tracking_reward(1.5,False)
    assert ground_tracking_reward(0,True,True)==-5
    result=check_motion_and_capture(args.stage,args.seed,args.output)
    (args.output/f"stage-{args.stage}-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
