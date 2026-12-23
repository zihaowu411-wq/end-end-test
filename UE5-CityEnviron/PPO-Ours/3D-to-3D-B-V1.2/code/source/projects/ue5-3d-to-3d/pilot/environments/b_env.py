"""Stage-B Gymnasium adapter. Requires a qualified simulator backend."""
from dataclasses import dataclass
import math
from typing import Protocol

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from environments.stage_b_score import Geometry, StageBScore
from simulation.frame_fence import CONTROL_PERIOD_NS
from simulation.math3d import Pose


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    state_stamp_ns: int
    image_stamp_ns: int
    observer: Pose
    target: Pose
    geometry: Geometry
    route_complete: bool = False


class StageBBackend(Protocol):
    def reset(self, *, seed: int, route_id: str | None) -> Frame: ...
    def advance(self, command: tuple[float, float, float, float]) -> Frame: ...
    def close(self) -> None: ...


class CityStageB(gym.Env):
    """Only pixels cross the observation boundary; reset clears episode counters."""

    metadata = {"render_modes": []}

    def __init__(self, backend: StageBBackend):
        super().__init__()
        self.backend = backend
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(0, 255, shape=(3, 144, 256), dtype=np.uint8)
        self.score = StageBScore()
        self._last_stamp: int | None = None

    def _checked_packet(self, frame: Frame, previous_stamp: int | None):
        stamp = frame.state_stamp_ns
        if type(stamp) is not int or type(frame.image_stamp_ns) is not int or stamp < 0:
            raise RuntimeError("Noninteger simulation timestamp")
        if frame.image_stamp_ns != stamp:
            raise RuntimeError("State/image timestamp mismatch")
        if previous_stamp is not None and stamp != previous_stamp + CONTROL_PERIOD_NS:
            raise RuntimeError("RGB frame is stale or not at the next action boundary")
        for pose in (frame.observer, frame.target):
            if not all(math.isfinite(x) for x in (pose.north, pose.east, pose.up, pose.yaw)):
                raise ValueError("Backend returned a nonfinite pose")
        arr = frame.rgb
        if not isinstance(arr,np.ndarray) or arr.shape != (144,256,3) or arr.dtype != np.uint8:
            raise ValueError("Expected one original RGB8 image in HWC layout")
        return np.ascontiguousarray(np.moveaxis(arr, -1, 0))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._last_stamp = None
        self.score.reset()
        seed32 = int(self.np_random.integers(0, 2**31-1))
        options = options or {}
        if set(options)-{"route_id"}:
            raise ValueError("Unsupported reset options")
        frame = self.backend.reset(seed=seed32, route_id=options.get("route_id"))
        obs = self._checked_packet(frame,None)
        if frame.route_complete or any(getattr(frame.geometry,k) for k in
                                       ("collision","horizontal_out","too_high","too_low")):
            raise RuntimeError("Invalid route initialization")
        self._last_stamp = frame.state_stamp_ns
        return obs, {}

    def step(self, action):
        if self._last_stamp is None or self.score.terminated:
            raise RuntimeError("Reset required")
        vector = np.asarray(action,dtype=np.float64)
        if vector.shape != (4,) or not np.all(np.isfinite(vector)):
            raise ValueError("Expected four finite control values")
        cmd = tuple(float(x) for x in np.clip(vector,-1.,1.))
        frame = self.backend.advance(cmd)
        try:
            obs = self._checked_packet(frame,self._last_stamp)
            score = self.score.step(frame.observer,frame.target,frame.geometry,
                                    route_complete=frame.route_complete)
        except Exception:
            # A corrupt transport packet cannot be silently retried as a valid action.
            self._last_stamp = None
            raise
        self._last_stamp = frame.state_stamp_ns
        info = {"episode_steps": self.score.steps,
                "episode_effective_frames": self.score.effective_steps,
                "episode_etr": self.score.etr}
        if score.terminated:
            info.update(episode_success=self.score.success,
                        termination_reasons=score.termination_reasons)
        return obs, score.reward, score.terminated, False, info

    def close(self):
        self._last_stamp = None
        return self.backend.close()
