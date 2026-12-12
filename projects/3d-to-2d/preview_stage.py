"""Render the Gazebo scenes and check the motion and tunnel geometry."""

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
from scene import STAGE_DURATION_S, LONG_TUNNEL_M, DRONE_ALTITUDE_M, DRONE_HORIZONTAL_SPEED_MPS, DT, NOMINAL_LEAD_M
from tracking_env import PHYSICS_STEPS, Pose, Pose_V


def external_picture(env, info):
    focus_x = (info["x"] + info["target_x"]) / 2 + .54
    focus_y = (info["y"] + info["target_y"]) / 2
    focus_z = 1.45
    side = 1 if env.task_stage == 2 and info["target_y"] > 0 else -1
    position = (focus_x-5.3,focus_y+side*6.0,6.20)
    return camera_picture(env, position, (focus_x, focus_y, focus_z))


def camera_picture(env, position, focus):
    dx, dy, dz = np.subtract(focus, position)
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
    lim_x,lim_y=env.arena_size[0]/2,env.arena_size[1]/2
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


def render_stage3(route, seed, output):
    """Plot the sampled ground path beside the two Gazebo entry views."""
    canvas = Image.new("RGB", (1680, 910), "#f6f8fb")
    draw = ImageDraw.Draw(canvas)
    ink = "#162d42"
    font_dir = Path("/usr/share/fonts/truetype/dejavu")
    title = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 34)
    bold = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 20)
    small = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 19)
    draw.text((40, 23), "Stage 3   /   Ground route and tunnel approaches", font=title, fill=ink)
    draw.text((1640, 32), f"Seed {seed:03d}     |     36 x 24 m     |     120 s",
              font=small, fill=ink, anchor="ra")

    left, top = 40, 122
    width, height = 1080, 720
    def point(x, y):
        return (round(left + width / 2 + 30 * x), round(top + height / 2 - 30 * y))

    slate, teal, amber, red = "#455e78", "#108577", "#ac630f", "#cb3449"
    legend = [(40, slate, "Solid block"), (270, teal, "Short tunnel"),
              (510, amber, "Long tunnel"), (750, red, "Ground vehicle route")]
    for x, color, text in legend:
        draw.rounded_rectangle((x, 83, x + 24, 99), radius=3, fill=color)
        draw.text((x + 34, 78), text, font=small, fill=ink)

    draw.rectangle((left, top, left + width, top + height), fill="#ffffff")
    for x in range(-18, 19, 3):
        draw.line((point(x, -12), point(x, 12)), fill="#e4eaf0", width=2)
    for y in range(-12, 13, 3):
        draw.line((point(-18, y), point(18, y)), fill="#e4eaf0", width=2)
    draw.rectangle((left, top, left + width, top + height), outline="#a2b0bc", width=2)
    for block in route.solids:
        a, b = block.width / 2, block.length / 2
        draw.rectangle((point(block.x-a, block.y+b), point(block.x+a, block.y-b)), fill=slate)
    for tunnel in route.tunnels:
        long = tunnel.width == LONG_TUNNEL_M
        color = amber if long else teal
        x, y = tunnel.x, tunnel.y
        a, b = tunnel.width / 2, tunnel.outer_span / 2
        draw.rectangle((point(x-a, y+b), point(x+a, y-b)),
                       fill="#ffe4b3" if long else "#b2e9dc", outline=color, width=2)
        for sign in (-1, 1):
            edge = y + sign * (b - tunnel.post_width / 2)
            draw.line((point(x-a, edge), point(x+a, edge)), fill=color, width=7)
    line = [point(x, y) for x, y in route.xy]
    draw.line(line, fill="white", width=10)
    draw.line(line, fill=red, width=6)
    for index in range(110, len(line)-40, 210):
        x, y = line[index]
        angle = route.yaw[index]
        dx, dy = math.cos(angle), -math.sin(angle)
        draw.polygon([(x+11*dx, y+11*dy), (x-9*dx-9*dy, y-9*dy+9*dx),
                      (x-9*dx+9*dy, y-9*dy-9*dx)], fill=red)
    for index, name in ((0, "Start"), (-1, "Finish")):
        x, y = line[index]
        draw.ellipse((x-9, y-9, x+9, y+9), fill=red, outline="white", width=2)
        draw.rounded_rectangle((x-43, y-46, x+43, y-16), radius=6, fill=ink)
        draw.text((x, y-32), name, font=small, fill="white", anchor="mm")
    draw.text((40, 860), "Grid spacing  3 m", font=small, fill=ink)
    short_count = route.tunnel_modes[:3].count("through")
    long_count = route.tunnel_modes[3:].count("through")
    draw.text((1120, 860), f"Passages   /   {short_count} short     {long_count} long",
              font=small, fill=ink, anchor="ra")
    for y, kind, name in [(122, "short", "Short tunnel   /   1.2 m"),
                          (509, "long", "Straight tunnel   /   5.6 m")]:
        draw.text((1150, y-37), name, font=bold, fill=ink)
        with Image.open(output / f"stage-3-{kind}.png") as picture:
            canvas.paste(picture.resize((490, 338), getattr(Image, "Resampling", Image).LANCZOS),
                         (1150, y))
    draw.text((1150, 860), "Gazebo   /   Entrance views", font=small, fill=ink)
    canvas.save(output / "stage-3.png")


def stage3_views(env, output):
    # Select actual approaches in travel order, including reverse-direction lanes.
    captures = {}
    for tunnel, mode in zip(env.tunnels, env.route.tunnel_modes):
        if mode != "through":
            continue
        points = env.route.xy
        inside = ((abs(points[:, 0] - tunnel.x) <= tunnel.width / 2) &
                  (abs(points[:, 1] - tunnel.y) < tunnel.inner_span / 2))
        entry = int(np.flatnonzero(inside)[0])
        index = max(1, entry - 26)
        sign = np.sign(np.cos(env.route.yaw[entry]))
        kind = "long" if tunnel.width == LONG_TUNNEL_M else "short"
        if kind not in captures or index < captures[kind][0]:
            captures[kind] = (index, tunnel, sign)
    assert set(captures) == {"short", "long"}
    for kind, (index, tunnel, sign) in captures.items():
        scale = 1.0 if kind == "long" else 0.75
        side = 1 if tunnel.y < 0 else -1
        focus = (tunnel.x - sign * 0.65, tunnel.y, 1.15)
        eye = (focus[0] - sign * 6.7 * scale, focus[1] + side * 4.1 * scale, 3.9 * scale)
        target = env.target_pose(index)
        pursuer = Pose(target.x - NOMINAL_LEAD_M, target.y, 0., DRONE_ALTITUDE_M)
        env._teleport(pursuer, target, use_pose_altitude=True)
        env.advance(2 * PHYSICS_STEPS)
        scene, rgb = camera_picture(env, eye, focus)
        scene.save(output / f"stage-3-{kind}.png")
        rgb.save(output / f"stage-3-{kind}-rgb.png")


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
        if stage == 3:
            stage3_views(env, output)
            render_stage3(env.route, seed, output)
            _, info = env.reset(seed=seed)
            capture_index = None
        elif stage == 1:
            capture_x = -4.0
        else:
            through = [t for t, mode in zip(env.tunnels, env.route.tunnel_modes) if mode == "through"]
            first = through[0] if through else env.tunnels[0]
            capture_x = first.x - first.width / 2 - .90
        if stage != 3:
            capture_index=int(np.argmin(abs(env.route.xy[:,0]-capture_x)))
        occluded_inside=visible_after_tunnel=inside=0
        visited_tunnels=set()
        after=False
        image_written = stage == 3
        red_pixels = None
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
        if stage in (2, 3):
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
    p.add_argument("--stage",type=int,choices=tuple(STAGE_DURATION_S),required=True)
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
