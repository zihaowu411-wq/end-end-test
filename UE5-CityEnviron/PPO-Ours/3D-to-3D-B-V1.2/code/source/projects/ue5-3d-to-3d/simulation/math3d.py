"""ENU-like North/East/Up experiment frame and NED SDK conversions."""
from dataclasses import dataclass
import math
from typing import Sequence

PERIOD_NS = 50_000_000
DT = PERIOD_NS / 1e9

@dataclass(frozen=True)
class Pose:
    # World axes: north, east, up. Positive yaw turns north toward east.
    north: float
    east: float
    up: float
    yaw: float

    def sdk(self) -> dict:
        return {
            "frame_id": "DEFAULT_FRAME",
            "translation": {"x": self.north, "y": self.east, "z": -self.up},
            "rotation": {"x": 0., "y": 0., "z": math.sin(self.yaw / 2),
                         "w": math.cos(self.yaw / 2)},
        }

    @classmethod
    def from_sdk(cls, payload: dict):
        p, q = payload["translation"], payload["rotation"]
        yaw = math.atan2(2 * (q["w"]*q["z"] + q["x"]*q["y"]),
                         1 - 2*(q["y"]**2 + q["z"]**2))
        return cls(p["x"], p["y"], -p["z"], yaw)

    def advance(self, command: Sequence[float], dt=DT):
        vals = tuple(command)
        if len(vals) != 4 or any(not math.isfinite(a) for a in vals):
            raise ValueError("Need four finite commands")
        a, b, c, d = (min(1., max(-1., a)) for a in vals)
        u, v, w = .75 * (a + 1), b, 1.5 * c
        yaw = self.yaw + w * dt
        # Exact integral under constant body-frame velocity and yaw rate.
        if abs(w * dt) < 1e-8:
            x, y = math.cos(self.yaw) * dt, math.sin(self.yaw) * dt
        else:
            x = (math.sin(yaw) - math.sin(self.yaw)) / w
            y = (math.cos(self.yaw) - math.cos(yaw)) / w
        return Pose(self.north + u * x - v * y, self.east + u * y + v * x,
                    self.up + .8 * d * dt, math.remainder(yaw, 2*math.pi))
