"""Stage 1 adds a pre-action target label, without touching the V6 transition."""
from pathlib import Path
from functools import partial
import time
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from city_c import CWorld, scene_boxes, tracking_env


def camera_label(horizontal, elevation, visible, tan_half_v=1.0):
    """Image plane in [-1,1], positive right and down. Gazebo uses left/up."""
    if not visible:
        return np.zeros(3, dtype=np.float32)
    u = -np.tan(horizontal) / np.tan(tracking_env.HORIZONTAL_FOV_HALF_RAD)
    v = -np.tan(elevation) / tan_half_v
    if max(abs(u), abs(v)) > 1.0001 or not np.isfinite([u, v]).all():
        raise ValueError('Invalid visible camera projection')
    return np.array([u, v, 1.], dtype=np.float32)


class WorldS1(CWorld):
    def step(self, action):
        if self.teacher:
            with self.condition:
                stamp, pursuer, target = self.poses[-1]
                if stamp != self.sim_stamp:
                    raise RuntimeError('pre-action state and image step mismatch')
                _, bearing, elevation = self.camera_projection(pursuer, target)
                # Uses the same geometric FOV and occlusion model as the V6 reward.
                visible = self.measure(pursuer, target, False)['visible']
                uv = camera_label(bearing, elevation, visible, self.vertical_fov_tangent())
        obs, reward, terminated, truncated, info = super().step(action)
        if self.teacher:
            info['_target_only'] = uv
        return obs, reward, terminated, truncated, info


def make_one(directory, index):
    time.sleep(.7 * index)
    path = Path(directory) / f'env-{index:02d}'
    env = WorldS1(path, 'train', teacher=True)
    return Monitor(env, str(path / 'episodes'), info_keywords=(
        'route_id', 'route_seed', 'route_mode', 'collision', 'focus_hit',
        'boundary', 'valid_steps', 'is_success'))


def training_env(path, n):
    return SubprocVecEnv([partial(make_one, str(path), i) for i in range(n)],
                         start_method='spawn')
