"""Inject only D-VAT motion, observation and reward into the archived Gazebo tasks."""
from collections import deque
from pathlib import Path
import sys
import numpy as np
from gymnasium import spaces

from . import physics
from .config import DT, FRAMES, GAP, HEIGHT, WIDTH


def xyz(p):
    return np.array([p.x, p.y, p.z], dtype=float)


class PaperTracking:
    """Keep model-based integration outside the policy, as in Fig. 2."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frames = deque(maxlen=FRAMES)
        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(0, 255, (FRAMES, 3, HEIGHT, WIDTH), np.uint8),
            "relative": spaces.Box(-np.inf, np.inf, (9,), np.float32),
        })

    def _inputs(self, image, relative):
        self.frames.appendleft(image)
        while len(self.frames) < FRAMES:
            self.frames.append(image)
        return {"rgb": np.stack(self.frames),
                "relative": relative.reshape(9).astype(np.float32)}

    def reset(self, *, seed=None, options=None):
        # Calls the original B/C1/C2 random generator, settlement and measurement.
        image, info = super().reset(seed=seed, options=options)
        self.frames.clear()
        with self.condition:
            _, pursuer, target = self.poses[-1]
        self.flight = physics.Flight.stationary(xyz(pursuer), pursuer.yaw)
        self.target_position = xyz(target)
        # Initial tangent from the scripted first segment, only for the critic.
        self.drive(self.target, *self.target_command())
        self.target_v = (xyz(self.next_target_pose(target)) - self.target_position) / DT
        relative = self.flight.relative(self.target_position, self.target_v, np.zeros(3))
        return self._inputs(image, relative), info

    def _render_pair(self, target):
        # Frozen _teleport is yaw-only. At reset it is correct. During flight send
        # the full quaternion so that the Gazebo camera inclines with the MAV.
        from gz.msgs10.pose_v_pb2 import Pose_V
        poses = Pose_V()
        for name, position, quat in (
            ("pursuer", self.flight.position, self.flight.attitude),
            ("target", xyz(target), (np.cos(target.yaw/2), 0., 0., np.sin(target.yaw/2))),
        ):
            msg = poses.pose.add(name=name)
            msg.position.x, msg.position.y, msg.position.z = map(float, position)
            q = msg.orientation
            q.w, q.x, q.y, q.z = map(float, quat)
        self.request("/world/one_pillar/set_pose_vector", poses)
        return self.advance()

    def step(self, action):
        # Do not call the PPO reward path, including on terminal transitions.
        u = physics.control(action)
        self.flight.advance(u)
        with self.condition:
            target = self.poses[-1][2]
        self.drive(self.target, *self.target_command())
        planned = self.next_target_pose(target)
        p = xyz(planned)
        v = (p - self.target_position) / DT
        a = (v - self.target_v) / DT
        self.target_position, self.target_v = p, v
        pursuer, target, collided = self._render_pair(planned)
        self.elapsed += 1
        info = self.measure(pursuer, target, collided)
        failed = bool(collided or self.outside(pursuer))
        if failed:
            info["valid"] = False
        if self.stage in ("C1", "C2"):
            info.update(target_first_crossing_direction=self.first_crossing_direction,
                        target_crossing=self.elapsed in self.crossing_steps,
                        pillar_clearance_m=self.minimum_pillar_clearance(pursuer))
        info.update(target_vz=float(v[2]), thrust_n=float(u[0]), rates_rad_s=u[1:].tolist(),
                    time_limit=not failed and self.elapsed >= self.duration)
        rel = self.flight.relative(p, v, a)
        observation = self._inputs(self.observation(), rel)
        # The frozen C2 protocol treats a complete route as a finite horizon terminal.
        return observation, physics.reward(rel, u), failed or info["time_limit"], False, info


def make_env(engine, directory, stage, rtf=30):
    source = Path(engine).resolve() / "visual-tracking"
    sys.path.insert(0, str(source))
    import tracking_env as base
    import quad_tracking_env as quad
    import multi_pillar_env as multi
    import c2_layout
    for module in (base, quad, multi, c2_layout):
        if Path(module.__file__).resolve().parent != source:
            raise RuntimeError(f"Unexpected environment module {module.__file__}")
    if base.DT != DT or base.TOLERANCE != 0.5:
        raise RuntimeError("Incompatible frozen protocol")
    parent = {"B": quad.FreeFlightQuadTracking, "C1": quad.FreeFlightC1QuadTracking,
              "C2": multi.FreeFlightC2QuadTracking}[stage]
    kwargs = {"B": {}, "C1": {"smooth_c1_route": True}, "C2": {"c2_route": "mixed"}}[stage]

    class Tracking(PaperTracking, parent):
        pass

    # The legacy constructor requires this token for a non-default gap. Our step()
    # does not dispatch to its reward, action mapping or clearance shaping.
    return Tracking(source.parent / "one_pillar.sdf", directory, stage=stage, rtf=rtf,
                    camera_resolution=(WIDTH, HEIGHT), target_gap_m=GAP,
                    tracking_reward=base.SAFE_EFFECTIVE_TRACKING, **kwargs)
