"""Fixed-altitude X3 following a red differential-drive vehicle with RGB."""

from copy import deepcopy
from contextlib import contextmanager
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from corridors import STAGES, STAGE_3B_RGB, STAGE_3C_RGB, PROJECTED_TUNNELS, ARENAS, REAR_STAGE, REAR_STAGES, altitude_for, car_block_gap, new_route
from course_sight import BODY_Z, TRACK_RADIUS_M, body_xy, camera_visibility, sight
import gymnasium as gym
import numpy as np

from scene import (
    ARENA_SIZE_M, STAGE3_ARENA_M, CAMERA_HFOV_RAD, CAMERA_PITCH_RAD, CAMERA_Z_OFFSET_M, CAR_BOUND_RADIUS_M, CAR_ROOF_Z_M,
    CAR_CHASSIS_Z_M, CAR_ROOF_OFFSET_M, DRONE_ALTITUDE_M, DRONE_BOTTOM_OFFSET_M,
    DRONE_HORIZONTAL_SPEED_MPS, DT, RGB_SIZE, STAGE_DURATION_S, make_ground_route,
)

SHARED = Path(__file__).resolve().parents[2] / "gazebo-occlusion-one-pillar"
sys.path.insert(0, str(SHARED / "visual-tracking"))

from quad_tracking_env import IdealQuadTracking, X3_ASSETS, X3_DEMO, set_visual_color, x3_model
from tracking_env import GazeboTracking, PHYSICS_STEPS, Pose, write_world


DISTANCE_WEIGHT = .40
CENTER_WEIGHT = .30
HEADING_WEIGHT = .30
DISTANCE_SCALE_M = 0.85
SMOOTH_WEIGHT = 0.65
VALID_WEIGHT = 0.35
LOST_PENALTY = 0.15
FAILURE_REWARD = -5.0
CAMERA_TAN = math.tan(CAMERA_HFOV_RAD / 2)
REAR_DRONE_SPEED_MPS = 1.60
MAX_YAW_RATE = 1.5  # rad/s, same yaw convention as the ideal X3
ROOF_BACK_M = .11  # roof centre is behind the chassis origin


def optical_lead_m(altitude):
    return (altitude + CAMERA_Z_OFFSET_M - CAR_ROOF_Z_M) / math.tan(CAMERA_PITCH_RAD)


def shifted(x, y, yaw, distance):
    return x+distance*math.cos(yaw), y+distance*math.sin(yaw)


def rear_start(target, lead, altitude, direction, gap):
    x, y = shifted(target.x, target.y, target.yaw, -lead-ROOF_BACK_M)
    x, y = shifted(x, y, direction+target.yaw, gap)
    return Pose(x, y, target.yaw, altitude)


def rear_motion(current, action):
    # Only the command and current aircraft pose enter the simulator integrator.
    v = np.asarray(action, dtype=np.float32)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError('Expected finite [forward, left, yaw_rate] actions')
    v = v.clip(-1, 1)
    local = REAR_DRONE_SPEED_MPS*v[:2]/max(1.,float(np.linalg.norm(v[:2])))
    omega = MAX_YAW_RATE*float(v[2])
    moved = IdealQuadTracking.integrate_pose(current, (*map(float,local), omega))
    world = np.array([(moved.x-current.x)/DT, (moved.y-current.y)/DT])
    command = dict(forward_mps=float(local[0]), left_mps=float(local[1]), yaw_rate_radps=omega)
    return Pose(moved.x, moved.y, moved.yaw, current.z), world, command



def ground_tracking_reward(error, visible, failed=False, *, center_score=None, yaw_error_rad=None):
    """Stages 1, 2A and 2B use range, image centering and car-heading alignment. Other stages use scalar error."""
    if failed:
        return FAILURE_REWARD
    distance_score = 1 / (1 + (error / DISTANCE_SCALE_M) ** 2)
    if center_score is not None:
        if not visible:
            return -LOST_PENALTY
        # Forward-only car: the car heading is the tangent of its path.
        # This term shapes reward only. It never enters the policy observation.
        heading_score = .5 * (1. + math.cos(yaw_error_rad))
        distance_score = (DISTANCE_WEIGHT * distance_score + CENTER_WEIGHT * center_score
                          + HEADING_WEIGHT * heading_score)
    valid = visible and error <= TRACK_RADIUS_M
    return SMOOTH_WEIGHT * distance_score + VALID_WEIGHT * valid - LOST_PENALTY * (not visible)


def hold_kinematic_pose(model):
    for plugin in model.findall("plugin"):
        model.remove(plugin)
    for link in model.findall("link"):
        gravity = link.find("gravity")
        if gravity is None:
            gravity = ET.SubElement(link, "gravity")
        gravity.text = "false"
    ET.SubElement(model, "plugin", filename="gz-sim-velocity-control-system",
                  name="gz::sim::systems::VelocityControl")


@contextmanager
def gazebo_startup(directory, stage):
    """Serialize only the initial load of the multi-segment RGB worlds."""
    if stage not in (STAGE_3B_RGB, STAGE_3C_RGB):
        yield
        return
    import fcntl
    root = Path(directory).resolve().parent
    # Evaluation workers are nested in separate batches under one run.
    if root.name.startswith("batch-"):
        root = root.parent
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".gazebo-start.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class GroundVehicleTracking(GazeboTracking):
    """Use synchronized Gazebo rendering with ideal horizontal velocity control."""

    neutral_action = (0.0, 0.0)
    spawn_z = DRONE_ALTITUDE_M

    def __init__(self, directory, stage=1, *, record=False, rtf=30):
        if stage not in STAGE_DURATION_S and stage not in STAGES:
            raise ValueError("Unknown ground stage")
        self.task_stage = stage
        self.rear_follow = stage in REAR_STAGES
        if self.rear_follow:
            self.neutral_action = (0., 0., 0.)
        self.spawn_z = altitude_for(stage)
        self.nominal_lead_m = optical_lead_m(self.spawn_z)
        self.arena_size = STAGE3_ARENA_M if stage == 3 else ARENA_SIZE_M
        self.course = stage in STAGES
        self.sampler = new_route if self.course else make_ground_route
        if self.course:
            self.arena_size = ARENAS[stage]
        self.set_obstacles(self.sampler(stage, np.random.default_rng(0)))
        with gazebo_startup(directory, stage):
            super().__init__(SHARED / "one_pillar.sdf", directory, stage="A", record=record,
                             rtf=rtf, remove_pillar=True, camera_resolution=RGB_SIZE)

    def set_obstacles(self, route):
        self.solids = route.solids
        self.tunnels = route.tunnels
        parts = [part for tunnel in self.tunnels for part in tunnel.components()]
        if self.task_stage == STAGE_3C_RGB:
            # Gazebo resets change the poses only. Sort by physical dimensions
            # to match the 10 end sections and 84 interior sections on every map.
            parts.sort(key=lambda b: (b.width, b.length, b.height, b.base_z))
        self.obstacles = (*self.solids, *parts)
        self.ground_obstacles = tuple(block for block in self.obstacles if block.base_z <= CAR_ROOF_Z_M)
        self.maximum_obstacle_height = max((block.top for block in self.obstacles), default=0.0)
        if self.maximum_obstacle_height >= self.spawn_z - DRONE_BOTTOM_OFFSET_M:
            raise ValueError("An obstacle reaches the drone's flight envelope")

    def build_world(self, template, output, rtf):
        tree = ET.parse(template)
        world = tree.getroot().find("world")
        for size in world.findall("model[@name='floor']//box/size"):
            size.text = f"{self.arena_size[0]} {self.arena_size[1]} 0.12"
        old_pursuer = world.find("model[@name='pursuer']")
        camera = deepcopy(old_pursuer.find("link/sensor[@name='front_rgb']"))
        camera.find("pose").text = f"0 0 {CAMERA_Z_OFFSET_M} 0 {CAMERA_PITCH_RAD} 0"
        camera.find("camera/horizontal_fov").text = str(CAMERA_HFOV_RAD)
        source = ET.parse(X3_ASSETS / "model.sdf").getroot().find("model")
        demo = ET.parse(X3_DEMO).getroot().find("world/include")
        pursuer = x3_model("pursuer", f"-7 -0.65 {self.spawn_z} 0 0 0", "0.03 0.27 0.95 1",
                           source, demo)
        pursuer.find("link[@name='chassis']").append(camera)
        hold_kinematic_pose(pursuer)
        world.remove(old_pursuer)
        world.append(pursuer)
        car = world.find("model[@name='target']")
        car.find("pose").text = f"-7 0 {CAR_CHASSIS_Z_M} 0 0 0"
        hold_kinematic_pose(car)
        for wheel_joint in car.findall("joint"):
            wheel_joint.set("type", "fixed")
            axis = wheel_joint.find("axis")
            if axis is not None:
                wheel_joint.remove(axis)
        for name in ("body", "top"):
            set_visual_color(car.find(f"link[@name='chassis']/visual[@name='{name}']"), "0.99 0.055 0.035 1")
        block_template = world.find("model[@name='pillar']")
        for index, block in enumerate(self.obstacles, 1):
            item = deepcopy(block_template)
            item.set("name", f"low_block_{index:02d}")
            item.find("pose").text = f"{block.x} {block.y} {block.base_z + block.height / 2} 0 0 {getattr(block, 'yaw', 0.)}"
            for size in item.findall(".//box/size"):
                size.text = f"{block.width} {block.length} {block.height}"
            for visual in item.findall(".//visual"):
                set_visual_color(visual, "0.66 0.77 0.86 1")
            world.append(item)
        modified = output.with_name("ground-tracking-template.sdf")
        tree.write(modified, encoding="utf-8", xml_declaration=True)
        write_world(modified, output, "A", self.record, rtf, remove_pillar=True,
                    camera_resolution=self.camera_resolution)
        if self.record:
            rendered = ET.parse(output)
            observer = rendered.getroot().find("world/model[@name='overview']")
            observer.find("pose").text = f"-10 -13 14 0 {0.64} {0.92}"
            sensor = observer.find("link/sensor")
            sensor.find("camera/horizontal_fov").text = "1.22"
            sensor.find("camera/image/width").text = "1000"
            sensor.find("camera/image/height").text = "690"
            rendered.write(output, encoding="utf-8", xml_declaration=True)

    def target_pose(self, step):
        x, y = self.route.xy[step]
        return Pose(float(x), float(y), float(self.route.yaw[step]), CAR_CHASSIS_Z_M)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.elapsed = 0
        self.valid_steps = 0
        self.clear_steps = 0
        self.previous_velocity = None
        self.route = self.sampler(self.task_stage, self.np_random)
        if self.course:
            self.portal_ids = np.full(len(self.route.xy), -1, dtype=int)
            for k, tunnel in enumerate(self.route.tunnels):
                self.portal_ids[tunnel.membership(self.route.xy)] = k
        self.set_obstacles(self.route)
        obstacle_poses = tuple(
            (f"low_block_{index:02d}", Pose(block.x, block.y, yaw=getattr(block,"yaw",0.), z=block.base_z + block.height / 2))
            for index, block in enumerate(self.obstacles, 1)
        )
        self.duration = len(self.route.xy) - 1
        target = self.target_pose(0)
        # Consume the same two draws so subsequent training routes stay paired.
        direction = self.np_random.uniform(-math.pi, math.pi)
        gap = self.np_random.uniform(0.38, 0.82)
        if self.rear_follow:
            start = rear_start(target, self.nominal_lead_m, self.spawn_z, 0., 0.)
        else:
            start = Pose(target.x - self.nominal_lead_m + gap * math.cos(direction),
                         target.y + gap * math.sin(direction), 0.0, self.spawn_z)
        for _ in range(self.reset_attempts):
            self._teleport(start, target, pillars=obstacle_poses, use_pose_altitude=True)
            pursuer, observed_target, collided = self.advance(4 * PHYSICS_STEPS)
            yaw_ready = (not self.rear_follow or
                         (abs(math.remainder(pursuer.yaw-start.yaw,math.tau)) < .01 and
                          abs(math.remainder(observed_target.yaw-target.yaw,math.tau)) < .01))
            if (yaw_ready and not collided and math.dist((pursuer.x,pursuer.y,pursuer.z),(start.x,start.y,start.z)) < .025
                    and math.dist((observed_target.x,observed_target.y,observed_target.z),
                                  (target.x,target.y,target.z)) < .025):
                return self.observation(), self.measure_ground(pursuer, observed_target, collided)
        raise RuntimeError("The fixed-height drone and ground target did not settle at reset")

    def measure_ground(self, pursuer, target, collided):
        distance = math.hypot(target.x - pursuer.x, target.y - pursuer.y)
        camera = (pursuer.x, pursuer.y, pursuer.z + CAMERA_Z_OFFSET_M)
        roof = (target.x - ROOF_BACK_M * math.cos(target.yaw), target.y - ROOF_BACK_M * math.sin(target.yaw),
                target.z + CAR_ROOF_OFFSET_M)
        dx, dy, dz = (b - a for a, b in zip(camera, roof))
        sin_pitch, cos_pitch = math.sin(CAMERA_PITCH_RAD), math.cos(CAMERA_PITCH_RAD)
        yaw = pursuer.yaw if self.rear_follow else 0.
        forward, left = body_xy(dx, dy, yaw)
        depth = forward * cos_pitch - dz * sin_pitch
        up = forward * sin_pitch + dz * cos_pitch
        if depth > 0:
            u = -left / (depth * CAMERA_TAN)
            v = -up / (depth * CAMERA_TAN * RGB_SIZE[1] / RGB_SIZE[0])
        else:
            u = v = math.inf
        in_view = depth > 0 and abs(u) <= 1 and abs(v) <= 1
        error = math.hypot(forward - self.nominal_lead_m, left)
        rear_stats = {}
        if self.rear_follow:
            behind, cross = body_xy(dx, dy, target.yaw)
            rear_error = math.hypot(behind-self.nominal_lead_m, cross)
            rear_stats = dict(yaw=yaw, yaw_error_rad=math.remainder(target.yaw-yaw,math.tau),
                              behind_m=behind, cross_track_m=cross,
                              rear_error_m=rear_error, view_error_m=error)
            # Restore 2N's original roof-based reward independently of evaluation.
            if self.task_stage == REAR_STAGE:
                blocked = in_view and any(b.blocks_ray(camera, roof) for b in self.obstacles)
                rear_stats.update(reward_error_m=max(error, rear_error),
                                  reward_occluded=blocked,
                                  reward_visible=in_view and not blocked)
            # Yaw-enabled stages evaluate on body visibility and horizontal range.
            nominal_distance = self.nominal_lead_m + ROOF_BACK_M
            error = abs(distance - nominal_distance)
            clear, inside = camera_visibility(
                dict(x=pursuer.x, y=pursuer.y, z=pursuer.z, yaw=yaw,
                     target_x=target.x, target_y=target.y, target_z=target.z),
                self.obstacles)
            visible = clear and inside
            occluded = not clear and inside
            projected_center = max(0., 1. - math.hypot(u, v)) if inside else 0.
            center = projected_center if visible else 0.
            if self.task_stage in PROJECTED_TUNNELS:
                # Oracle projection is used for training reward only. Keep the RGB,
                # physical line of sight and evaluation flags unchanged.
                rear_stats.update(reward_in_fov=inside, reward_center_score=projected_center)
            rear_stats.update(nominal_distance_m=nominal_distance,
                              image_center_score=center, clear_los=clear)
        else:
            occluded = in_view and any(block.blocks_ray(camera, roof) for block in self.obstacles)
            visible = in_view and not occluded
        if self.rear_follow:
            clearance = min((car_block_gap(b, target.x, target.y, target.yaw)
                             for b in self.ground_obstacles), default=None)
        else:
            clearance = min((float(b.planar_distance(target.x, target.y)) - CAR_BOUND_RADIUS_M
                             for b in self.ground_obstacles), default=None)
        margin = pursuer.z - DRONE_BOTTOM_OFFSET_M - self.maximum_obstacle_height
        outside = abs(pursuer.x) > self.arena_size[0] / 2 - .45 or abs(pursuer.y) > self.arena_size[1] / 2 - .45
        altitude_allowed = abs(pursuer.z - self.spawn_z) <= .08 and margin > 0
        failed = collided or outside or not altitude_allowed or (clearance is not None and clearance <= 0)
        if self.task_stage in PROJECTED_TUNNELS:
            rear_stats['reward_valid'] = inside and error <= TRACK_RADIUS_M and not failed
        return dict(**rear_stats, time=self.elapsed * DT, distance=distance, tracking_error_m=error, x=pursuer.x, y=pursuer.y, z=pursuer.z,
                    target_x=target.x, target_y=target.y, target_z=target.z, target_yaw=target.yaw,
                    camera_u=u, camera_v=v, visible=visible, occluded=occluded,
                    valid=visible and error <= TRACK_RADIUS_M and not failed, collision=bool(collided),
                    target_in_tunnel=any(t.contains_ground_center(target.x, target.y) for t in self.tunnels),
                    tunnel_itinerary="/".join(self.route.tunnel_modes),
                    outside=outside, altitude_allowed=altitude_allowed, failed=bool(failed),
                    obstacle_clearance_vertical_m=margin, target_clearance_m=clearance,
                    episode_duration_steps=self.duration, image_stamp_ns=self.image_stamp, sim_stamp_ns=self.sim_stamp)

    def step(self, action):
        with self.condition:
            _, current, _ = self.poses[-1]
        commands = {}
        if self.rear_follow:
            moved, vel, commands = rear_motion(current, action)
            dest = Pose(moved.x, moved.y, moved.yaw, self.spawn_z)
        else:
            vel = np.asarray(action, dtype=np.float32).clip(-1, 1)
            if vel.shape != (2,):
                raise ValueError('Fixed-heading stages require two actions')
            vel = DRONE_HORIZONTAL_SPEED_MPS * vel / max(1.0, float(np.linalg.norm(vel)))
            dest = Pose(current.x + float(vel[0]) * DT, current.y + float(vel[1]) * DT, 0.0, self.spawn_z)
        target = self.target_pose(self.elapsed + 1)
        self._teleport(dest, target, use_pose_altitude=True)
        pursuer, observed_target, collided = self.advance()
        index = self.elapsed
        self.elapsed += 1
        info = self.measure_ground(pursuer, observed_target, collided)
        self.valid_steps += int(info["valid"])
        denominator = self.duration
        if self.rear_follow:
            self.clear_steps += int(info["clear_los"])
            info["episode_clear_steps"] = self.clear_steps
            denominator = self.clear_steps
        info.update(**commands, vx_mps=float(vel[0]), vy_mps=float(vel[1]),
                    target_v_mps=float(self.route.forward_speed[index]),
                    target_yaw_rate_radps=float(self.route.yaw_rate[index]),
                    episode_valid_rate=self.valid_steps / denominator if denominator else None)
        failed = info["failed"]
        finished = self.elapsed == self.duration
        reward = self.base_reward(info)
        if self.course:
            reward = self.course_reward(info, vel, reward)
        return self.observation(), reward, failed, finished and not failed, info


    def base_reward(self, info):
        if self.task_stage in PROJECTED_TUNNELS:
            return ground_tracking_reward(info["tracking_error_m"], info["reward_in_fov"], info["failed"],
                                          center_score=info["reward_center_score"],
                                          yaw_error_rad=info["yaw_error_rad"])
        if self.task_stage == REAR_STAGE:
            return ground_tracking_reward(info["reward_error_m"], info["reward_visible"], info["failed"])
        return ground_tracking_reward(info["tracking_error_m"], info["visible"], info["failed"],
                                      center_score=info.get("image_center_score"),
                                      yaw_error_rad=info.get("yaw_error_rad"))

    def course_reward(self, info, vel, standard):
        k = int(self.portal_ids[self.elapsed])
        tunnel = self.tunnels[k] if k >= 0 else None
        # The mask for evaluation refers to the car centre, not whether the drone can see it.
        assert info["target_in_tunnel"] == (k >= 0)
        geom = False
        lateral = longitudinal = 0.
        if self.task_stage not in PROJECTED_TUNNELS and tunnel and info.get("reward_occluded", info["occluded"]):
            roof_xy = (info["target_x"] - ROOF_BACK_M*math.cos(info["target_yaw"]),
                       info["target_y"] - ROOF_BACK_M*math.sin(info["target_yaw"]))
            eye = (info["x"],info["y"],info["z"]+CAMERA_Z_OFFSET_M)
            roof = (*roof_xy,info["target_z"]+CAR_ROOF_OFFSET_M)
            geom = any(b.blocks_ray(eye,roof) for b in tunnel.components())
            if geom:
                aim = shifted(info['x'], info['y'], info.get('yaw', 0.), self.nominal_lead_m)
                u, lateral = tunnel.project(*aim)
                t, _ = tunnel.project(*roof_xy)
                longitudinal = abs(u-t)
                if self.rear_follow:
                    # Turning the camera alone must not cancel a side-on position error.
                    q = shifted(info['x'], info['y'], info['target_yaw'], self.nominal_lead_m)
                    rear_u, rear_lateral = tunnel.project(*q)
                    lateral = max(lateral, rear_lateral)
                    longitudinal = max(longitudinal, abs(rear_u-t))
                standard = .65*(.6*math.exp(-.5*(lateral/.5)**2)
                                +.4*math.exp(-.5*(longitudinal/1.)**2))
        change = 0. if self.previous_velocity is None else math.dist(vel,self.previous_velocity)
        self.previous_velocity = tuple(vel)
        penalty = .10*min((change/.30)**2,1.)
        if self.rear_follow:
            clear, seen, tracked = info["clear_los"], info["visible"], info["valid"]
        else:
            clear, seen, tracked = sight(info, self.obstacles)
        info.update(clear_los=clear, visible_los=seen, tracked_los=tracked)
        info.update(portal_id=k, portal_kind=tunnel.kind if tunnel else 'none',
                    portal_length_m=tunnel.width if tunnel else 0.,
                    geometric_reward_active=geom, lateral_m=lateral, longitudinal_m=longitudinal,
                    delta_v_mps=change,smooth_penalty=penalty)
        return FAILURE_REWARD if info['failed'] else standard-penalty
