"""The B, C1, C2 Gazebo stages share the same signed commands and projected GC reward."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from .protocol import ACTIONS, HEIGHT, WIDTH, HZ, command, reward


def observation(image):
    import cv2
    if image.shape != (3, HEIGHT, WIDTH) or image.dtype != np.uint8:
        raise ValueError("Expected packed front-camera RGB in CHW order")
    # OpenCV receives RGB here, unlike DAT's BGR JPEG decoder. Preserve the exact
    # HWC memory reinterpretation in DAT process_frame after its BGR->RGB step.
    rgb = np.ascontiguousarray(image.transpose(1, 2, 0))
    pixels = cv2.resize(rgb, (84, 84)).astype(np.float32) / np.float32(255)
    return pixels.reshape(3, 84, 84)


class GCControl:
    """One action advances exactly one frozen control interval."""

    def step(self, action):
        vx, vy, yaw, vz = command(action)
        target_speed, target_yaw = self.target_command()
        self.drive(self.target, target_speed, target_yaw)
        # Bypass only the archived unipolar forward decoder and PPO reward path.
        self.drive(self.pursuer, vx, yaw, lateral=vy)
        self.pursuer_vertical_speed = vz
        pursuer, target, contact = self.advance_motion()
        self.elapsed += 1
        info = self.measure(pursuer, target, contact)
        failed = bool(contact or self.outside(pursuer))
        timeout = not failed and self.elapsed >= self.duration
        if failed:
            info["valid"] = False
        depth, b, e = self.camera_projection(pursuer, target)
        r = reward(depth, b, e)
        info.update(action=int(action), v=vx, lateral=vy, omega=yaw, vz=vz,
                    depth_m=depth, elevation_rad=e, time_limit=timeout,
                    target_speed=float(target_speed), target_vz=float(self.target_vertical_speed))
        if self.stage == "C2":
            info.update(target_crossing=self.elapsed in self.crossing_steps,
                        target_first_crossing_direction=int(self.first_crossing_direction),
                        pillar_clearance_m=self.minimum_pillar_clearance(pursuer))
        return observation(self.observation()), r, failed, timeout, info

    def reset(self, *, seed=None, options=None):
        image, info = super().reset(seed=seed, options=options)
        return observation(image), info


class Straight:
    """Flat, unobstructed target path in the stage-A world. Only used for CBT phase 1."""

    def build_world(self, template, output, rtf):
        super().build_world(template, output, rtf)
        tree = ET.parse(output)
        world = tree.getroot().find("world")
        if world.find("model[@name='pillar']") is not None:
            raise RuntimeError("Obstacle unexpectedly present in phase one")
        model = world.find("model[@name='target']")
        for visual in model.findall("link/visual"):
            for field in ("ambient", "diffuse"):
                visual.find(f"material/{field}").text = self.target_color
        tree.write(output, encoding="utf-8", xml_declaration=True)

    def sample_target_altitudes(self, rng):
        self.straight_speed = float(rng.uniform(.70, .80))
        return np.full(self.duration + 1, self.spawn_z)

    def target_command(self):
        return self.straight_speed, 0.


def make_env(engine, directory, stage, color_seed=0, rtf=30, record=False):
    from gymnasium import spaces
    src = Path(engine).resolve() / "visual-tracking"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import tracking_env as base
    import quad_tracking_env as quad
    import multi_pillar_env as multi
    import c2_layout
    for module in (base, quad, multi, c2_layout):
        if Path(module.__file__).resolve().parent != src:
            raise RuntimeError(f"Unexpected engine source: {module.__file__}")
    if (base.CONTROL_HZ, base.CAMERA_HZ, base.TOLERANCE, base.HORIZONTAL_FOV_HALF_DEG,
            quad.QuadTracking.camera_x) != (HZ, HZ, .5, 35., .27):
        raise ValueError("Mismatched frozen protocol")

    class Free3D(GCControl, quad.FreeFlightQuadTracking):
        pass

    class Single(GCControl, quad.FreeFlightC1QuadTracking):
        pass

    class Complex(GCControl, multi.FreeFlightC2QuadTracking):
        pass

    cls = {"B": Free3D, "C1": Single, "C2": Complex}[stage]
    options = {}
    if stage == "C1":
        options.update(c1_pillar_count=1, smooth_c1_route=True, transverse_clearance_shaping=False)
    elif stage == "C2":
        options.update(c2_route="mixed", transverse_clearance_shaping=False)
    # The archive requires this token to permit a 2 m reset. Its reward is never called.
    env = cls(src.parent / "one_pillar.sdf", directory, stage=stage, rtf=rtf,
              camera_resolution=(WIDTH, HEIGHT), target_gap_m=2., record=record,
              tracking_reward=base.SAFE_EFFECTIVE_TRACKING, **options)
    env.action_space = spaces.Discrete(len(ACTIONS))
    env.observation_space = spaces.Box(0., 1., (3, 84, 84), dtype=np.float32)
    return env
