"""Stage-B scoring, separated from observations and renderer transport."""
from dataclasses import dataclass
import math

from simulation.math3d import Pose


PLAN_STEPS = 240
CAMERA_OFFSET_M = 0.27
HALF_HORIZONTAL_FOV = math.radians(35.0)
HALF_HORIZONTAL_TAN = math.tan(HALF_HORIZONTAL_FOV)
HALF_VERTICAL_TAN = HALF_HORIZONTAL_TAN * 144 / 256


@dataclass(frozen=True)
class Projection:
    distance_m: float
    inside_fov: bool
    horizontal_error_rad: float
    vertical_error_normalized: float


def project(observer: Pose, target: Pose) -> Projection:
    """Geometric center projection. The policy never sees this result."""
    dn = target.north - observer.north
    de = target.east - observer.east
    du = target.up - observer.up
    dist = math.sqrt(dn*dn + de*de + du*du)
    c, s = math.cos(observer.yaw), math.sin(observer.yaw)
    fwd = c*dn + s*de - CAMERA_OFFSET_M
    right = -s*dn + c*de
    az = math.atan2(right, fwd)
    if fwd <= 0:
        return Projection(dist, False, az, math.inf)
    vert = du / (fwd * HALF_VERTICAL_TAN)
    inside = abs(right) <= fwd * HALF_HORIZONTAL_TAN and abs(vert) <= 1.0
    return Projection(dist, inside, az, vert)


@dataclass(frozen=True)
class Geometry:
    """Same-tick facts from a qualified simulator geometry provider."""

    line_clear: bool
    collision: bool = False
    horizontal_out: bool = False
    too_high: bool = False
    too_low: bool = False

    def __post_init__(self):
        if any(type(v) is not bool for v in vars(self).values()):
            raise TypeError("Geometry requires explicit boolean facts")
        if self.too_high and self.too_low:
            raise ValueError("Altitude cannot be above and below the limits")


@dataclass(frozen=True)
class StepScore:
    reward: float
    effective: bool
    visible: bool
    terminated: bool
    termination_reasons: tuple[str, ...]


class StageBScore:
    """The denominator always stays at 240, including early failures."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.steps = 0
        self.effective_steps = 0
        self.terminated = False
        self.success = False
        self.reasons: tuple[str, ...] = ()

    @property
    def etr(self):
        return self.effective_steps / PLAN_STEPS

    def step(self, observer: Pose, target: Pose, geometry: Geometry, *, route_complete: bool = False):
        if self.terminated:
            raise RuntimeError("Reset the episode before the next step")
        if type(route_complete) is not bool:
            raise TypeError("route_complete must be a boolean milestone")
        facts = project(observer, target)
        if not math.isfinite(facts.distance_m):
            raise ValueError("Invalid pose distances")
        self.steps += 1
        reasons = tuple(k for k in ("collision", "horizontal_out", "too_high", "too_low")
                        if getattr(geometry, k))
        visible = facts.inside_fov and geometry.line_clear
        valid = visible and 1.5 <= facts.distance_m <= 2.5 and not reasons
        if reasons:
            reward = -5.0
        elif not visible:
            reward = 0.0
        else:
            d = math.exp(-0.5*((facts.distance_m-2.0)/0.95)**2)
            h = max(0.0, 1.0 - abs(facts.horizontal_error_rad)/HALF_HORIZONTAL_FOV)
            reward = 0.30*(0.80*float(valid) + 0.20*(0.70*d + 0.30*h))
        self.effective_steps += int(valid)
        at_horizon = self.steps == PLAN_STEPS
        self.terminated = bool(reasons) or at_horizon
        if self.terminated:
            self.success = not reasons and route_complete and 20*self.effective_steps >= 19*PLAN_STEPS
            self.reasons = reasons or tuple(
                cond for cond, failing in (("route_incomplete", not route_complete),
                                          ("tracking_rate", 20*self.effective_steps < 19*PLAN_STEPS))
                if failing)
        return StepScore(reward, valid, visible, self.terminated, self.reasons)
