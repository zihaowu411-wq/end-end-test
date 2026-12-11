"""Seeded nonholonomic ground routes and the shared stage geometry."""

from dataclasses import dataclass
import math

import numpy as np


CONTROL_HZ = 20
DT = 1 / CONTROL_HZ
ARENA_SIZE_M = (24.0, 16.0)
DRONE_ALTITUDE_M = 3.2
DRONE_BOTTOM_OFFSET_M = 0.30
DRONE_HORIZONTAL_SPEED_MPS = 1.3
CAR_CHASSIS_Z_M = 0.223
CAR_ROOF_OFFSET_M = 0.39
CAR_BOUND_RADIUS_M = 0.80
CAR_MIN_CLEARANCE_M = 0.12
CAMERA_Z_OFFSET_M = -0.22
CAMERA_HFOV_RAD = 1.22
CAMERA_PITCH_RAD = math.radians(55.0)
NOMINAL_LEAD_M = (DRONE_ALTITUDE_M + CAMERA_Z_OFFSET_M - CAR_CHASSIS_Z_M - CAR_ROOF_OFFSET_M) / math.tan(CAMERA_PITCH_RAD)
RGB_SIZE = (256, 144)
STAGE_DURATION_S = {1: 14, 2: 30}


@dataclass(frozen=True)
class LowBlock:
    x: float
    y: float
    width: float
    length: float
    height: float
    base_z: float = 0.0

    @property
    def top(self):
        return self.base_z + self.height

    def planar_distance(self, x, y):
        return np.hypot(np.maximum(abs(x - self.x) - self.width / 2, 0),
                        np.maximum(abs(y - self.y) - self.length / 2, 0))

    def blocks_ray(self, start, finish):
        lower = (self.x - self.width / 2, self.y - self.length / 2, self.base_z)
        upper = (self.x + self.width / 2, self.y + self.length / 2, self.top)
        enter, leave = 0.0, 1.0
        for origin, end, low, high in zip(start, finish, lower, upper):
            delta = end - origin
            if abs(delta) < 1e-12:
                if not low <= origin <= high:
                    return False
                continue
            a, b = sorted(((low - origin) / delta, (high - origin) / delta))
            enter, leave = max(enter, a), min(leave, b)
            if enter > leave:
                return False
        return True


LOW_BLOCKS = (
    LowBlock(-4.0, 0.0, 0.80, 0.50, 0.85),
    LowBlock(0.0, 0.0, 0.84, 0.50, 1.10),
    LowBlock(4.0, 0.0, 0.78, 0.50, 0.72),
    LowBlock(-6.0, 3.7, 1.65, 1.05, 0.60),
    LowBlock(-2.1, -4.0, 1.40, 1.20, 0.68),
    LowBlock(2.4, 5.0, 1.20, 2.80, 1.10),
    LowBlock(6.0, -3.7, 1.50, 1.20, 0.55),
)


@dataclass(frozen=True)
class Tunnel:
    x: float
    y: float
    width: float = 1.20
    outer_span: float = 2.80
    height: float = 1.10
    post_width: float = 0.18
    roof_thickness: float = 0.18

    @property
    def inner_span(self):
        return self.outer_span - 2 * self.post_width

    @property
    def inner_height(self):
        return self.height - self.roof_thickness

    def components(self):
        post_offset = (self.outer_span - self.post_width) / 2
        posts = tuple(LowBlock(self.x, self.y + sign*post_offset, self.width, self.post_width,
                               self.inner_height) for sign in (-1, 1))
        roof = LowBlock(self.x, self.y, self.width, self.outer_span,
                        self.roof_thickness, self.inner_height)
        return (*posts, roof)

    def contains_ground_center(self, x, y):
        return abs(x - self.x) <= self.width / 2 and abs(y - self.y) <= self.inner_span / 2


TUNNELS = (Tunnel(0.0, -1.72), Tunnel(0.0, 1.72))
STAGE2_OBSTACLES = (*LOW_BLOCKS, *(part for t in TUNNELS for part in t.components()))
CAR_ROOF_Z_M = CAR_CHASSIS_Z_M + CAR_ROOF_OFFSET_M
STAGE2_GROUND_OBSTACLES = tuple(block for block in STAGE2_OBSTACLES if block.base_z <= CAR_ROOF_Z_M)


@dataclass(frozen=True)
class GroundRoute:
    xy: np.ndarray
    yaw: np.ndarray
    forward_speed: np.ndarray
    yaw_rate: np.ndarray
    minimum_clearance: float | None


def make_ground_route(stage: int, rng: np.random.Generator) -> GroundRoute:
    """Parameterize y(x) by traveled distance to follow a differential-drive path."""
    seconds = STAGE_DURATION_S[stage]
    steps = seconds * CONTROL_HZ
    time = (np.arange(steps) + 0.5) * DT
    start = float(rng.uniform(-7.55, -7.35))
    side = int(rng.choice((-1, 1)))
    speed_phase = float(rng.uniform(-math.pi, math.pi))
    if stage == 1:
        amplitude = float(rng.uniform(0.50, 1.10))
        wave_number = float(rng.uniform(0.50, 0.69))
        phase = float(rng.uniform(-math.pi, math.pi))
        center = float(rng.uniform(-0.65, 0.65))
        speed = float(rng.uniform(0.53, 0.63)) + 0.08 * np.sin(0.82 * time + speed_phase)
    else:
        amplitude = float(rng.uniform(1.68, 1.77))
        wave_number = math.pi / 4
        phase = float(rng.uniform(-0.065, 0.065))
        center = float(rng.uniform(-0.035, 0.035))
        speed = float(rng.uniform(0.742, 0.775)) + 0.035 * np.sin(0.72 * time + speed_phase)

    def curve(x):
        angle = wave_number * x + phase
        c = np.cos(angle)
        derivative = -wave_number * np.sin(angle)
        if stage == 2:
            # Flatten the crests so the target passes straight through a portal.
            derivative *= (15 / 8) * (1 - c*c) ** 2
            c = c * (15 / 8 - 5 / 4 * c*c + 3 / 8 * c**4)
        return center + side * amplitude * c, side * amplitude * derivative

    grid_x = np.linspace(start, ARENA_SIZE_M[0] / 2 - CAR_BOUND_RADIUS_M, 8001)
    grid_y, _ = curve(grid_x)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(grid_x), np.diff(grid_y)))]
    travel = np.r_[0, np.cumsum(speed * DT)]
    if travel[-1] > arc[-1]:
        raise ValueError("Ground route would leave the field")
    x = np.interp(travel, arc, grid_x)
    y, tangent = curve(x)
    yaw = np.arctan(tangent)
    clearance = None
    if stage == 2:
        clearance = min(float(np.min(block.planar_distance(x, y))) - CAR_BOUND_RADIUS_M
                        for block in STAGE2_GROUND_OBSTACLES)
        if clearance < CAR_MIN_CLEARANCE_M or x[-1] <= 4.8:
            raise ValueError(f"Obstacle route lacks a safe passage: {clearance:.3f} m")
        portal = TUNNELS[(side + 1) // 2]
        inside = abs(x - portal.x) <= portal.width / 2
        if (not np.any(inside) or np.any(abs(y[inside] - portal.y) + CAR_BOUND_RADIUS_M >= portal.inner_span / 2)
                or CAR_ROOF_Z_M >= portal.inner_height):
            raise ValueError("The ground route does not fit through its tunnel opening")
    return GroundRoute(np.column_stack((x, y)), yaw, speed, np.diff(yaw) / DT, clearance)
