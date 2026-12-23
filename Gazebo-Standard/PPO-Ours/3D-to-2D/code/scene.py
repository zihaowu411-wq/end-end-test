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
STAGE3_ARENA_M = (36.0, 24.0)
STAGE_DURATION_S = {1: 14, 2: 30, 3: 120}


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


TUNNEL_OUTER_SIZE_M = (1.20, 2.80, 1.10)
SOLID_SIZES_M = (
    TUNNEL_OUTER_SIZE_M,
    (0.80, 0.50, 0.85),
    (0.84, 0.50, 1.10),
    (0.78, 0.50, 0.72),
    (1.65, 1.05, 0.60),
    (1.40, 1.20, 0.68),
    (1.50, 1.20, 0.55),
)
MIN_OBSTACLE_GAP_M = 0.85
CAR_ROOF_Z_M = CAR_CHASSIS_Z_M + CAR_ROOF_OFFSET_M


@dataclass(frozen=True)
class Tunnel:
    x: float
    y: float
    width: float = TUNNEL_OUTER_SIZE_M[0]
    outer_span: float = TUNNEL_OUTER_SIZE_M[1]
    height: float = TUNNEL_OUTER_SIZE_M[2]
    post_width: float = 0.18
    roof_thickness: float = 0.18

    @property
    def inner_span(self):
        return self.outer_span - 2 * self.post_width

    @property
    def inner_height(self):
        return self.height - self.roof_thickness

    def envelope(self):
        return LowBlock(self.x, self.y, self.width, self.outer_span, self.height)

    def components(self):
        post_offset = (self.outer_span - self.post_width) / 2
        posts = tuple(LowBlock(self.x, self.y + sign * post_offset, self.width, self.post_width,
                               self.inner_height) for sign in (-1, 1))
        roof = LowBlock(self.x, self.y, self.width, self.outer_span, self.roof_thickness, self.inner_height)
        return (*posts, roof)

    def contains_ground_center(self, x, y):
        return abs(x - self.x) <= self.width / 2 and abs(y - self.y) <= self.inner_span / 2


@dataclass(frozen=True)
class GroundRoute:
    xy: np.ndarray
    yaw: np.ndarray
    forward_speed: np.ndarray
    yaw_rate: np.ndarray
    minimum_clearance: float | None
    solids: tuple[LowBlock, ...] = ()
    tunnels: tuple[Tunnel, ...] = ()
    tunnel_modes: tuple[str, ...] = ()


def footprint_gap(a, b):
    dx = max(abs(a.x - b.x) - (a.width + b.width) / 2, 0.0)
    dy = max(abs(a.y - b.y) - (a.length + b.length) / 2, 0.0)
    return math.hypot(dx, dy)


def ground_route_clearance(block, x, y):
    return float(np.min(block.planar_distance(x, y))) - CAR_BOUND_RADIUS_M


def sample_solids(rng, gate_x, curve, tunnels, x, y):
    envelopes = [tunnel.envelope() for tunnel in tunnels]
    solids = []
    midpoints = (gate_x[:-1] + gate_x[1:]) / 2
    for index, size in enumerate(SOLID_SIZES_M):
        for _ in range(160):
            if index == 0:
                # Give the course a solid block to pass between two of the gates.
                px = float(rng.choice(midpoints) + rng.uniform(-0.10, 0.10))
                lane_y, _ = curve(px)
                py = float(lane_y + rng.choice((-1, 1)) * rng.uniform(2.58, 3.14))
            else:
                px = float(rng.uniform(-9.8, 9.8))
                py = float(rng.uniform(-6.0, 6.0))
            block = LowBlock(px, py, *size)
            if any(footprint_gap(block, other) < MIN_OBSTACLE_GAP_M for other in envelopes):
                continue
            if ground_route_clearance(block, x, y) < CAR_MIN_CLEARANCE_M:
                continue
            solids.append(block)
            envelopes.append(block)
            break
        else:
            return None
    return tuple(solids)


def sample_obstacle_route(rng):
    steps = STAGE_DURATION_S[2] * CONTROL_HZ
    midtime = (np.arange(steps) + 0.5) * DT
    gate_x = np.asarray((-4.65, 0.0, 4.65)) + rng.uniform(-0.48, 0.48, 3)
    left = float(rng.uniform(-8.65, -8.36))
    right = float(rng.uniform(9.55, 10.30))
    lane_y = np.clip(rng.uniform(-1.8, 1.8) + np.r_[0, np.cumsum(rng.uniform(-2.25, 2.25, 2))],
                     -2.5, 2.5)
    knot_x = np.r_[left, gate_x, right]
    knot_y = np.r_[lane_y[0] + rng.uniform(-1.55, 1.55), lane_y,
                   lane_y[-1] + rng.uniform(-1.65, 1.65)]
    flat = np.r_[0, rng.uniform(0.92, 1.12, 3), 0]

    def curve(x):
        y = np.zeros_like(x, dtype=float) + knot_y[0]
        tangent = np.zeros_like(y)
        for i, lateral_change in enumerate(np.diff(knot_y)):
            start = knot_x[i] + flat[i]
            length = knot_x[i + 1] - flat[i + 1] - start
            u = np.clip((x - start) / length, 0, 1)
            y += lateral_change * u**3 * (10 + u * (-15 + 6 * u))
            tangent += 30 * lateral_change * u**2 * (1 - u)**2 / length
        return y, tangent

    grid_x = np.linspace(left, right, 3001)
    grid_y, _ = curve(grid_x)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(grid_x), np.diff(grid_y)))]
    speed_shape = 1 + rng.uniform(0.055, 0.14) * np.sin(
        rng.uniform(0.34, 0.95) * midtime + rng.uniform(-math.pi, math.pi))
    speed = speed_shape * (arc[-1] / (speed_shape.sum() * DT))
    travel = np.r_[0, np.cumsum(speed * DT)]
    x = np.interp(travel, arc, grid_x)
    y, tangent = curve(x)
    yaw = np.arctan(tangent)
    yaw_rate = np.diff(yaw) / DT
    if np.max(abs(yaw_rate)) > 1.55:
        return None

    through = set(rng.choice(len(gate_x), int(rng.integers(0, 3)), replace=False).tolist())
    tunnels = []
    modes = []
    for i, (px, py) in enumerate(zip(gate_x, lane_y)):
        if i in through:
            tunnel_y = py + rng.uniform(-0.11, 0.11)
            modes.append("through")
        else:
            tunnel_y = py + rng.choice((-1, 1)) * rng.uniform(2.68, 3.28)
            modes.append("bypass")
        tunnels.append(Tunnel(float(px), float(tunnel_y)))

    ground_parts = tuple(part for tunnel in tunnels for part in tunnel.components() if part.base_z <= CAR_ROOF_Z_M)
    if min(ground_route_clearance(part, grid_x, grid_y) for part in ground_parts) < CAR_MIN_CLEARANCE_M:
        return None
    for tunnel, mode in zip(tunnels, modes):
        inside = (abs(x - tunnel.x) <= tunnel.width / 2) & (abs(y - tunnel.y) <= tunnel.inner_span / 2)
        if bool(inside.any()) != (mode == "through"):
            return None
        if mode == "through":
            centerline = abs(y[inside] - tunnel.y)
            if np.max(centerline) + CAR_BOUND_RADIUS_M >= tunnel.inner_span / 2 or CAR_ROOF_Z_M >= tunnel.inner_height:
                return None

    solids = sample_solids(rng, gate_x, curve, tunnels, grid_x, grid_y)
    if solids is None:
        return None
    clearance = min(ground_route_clearance(part, grid_x, grid_y) for part in (*solids, *ground_parts))
    return GroundRoute(np.column_stack((x, y)), yaw, speed, yaw_rate, clearance, solids, tuple(tunnels), tuple(modes))


STAGE3_SOLIDS = ((1.75, 1.35, 1.10), (1.75, 1.35, 1.10)) + SOLID_SIZES_M * 2
LONG_TUNNEL_M = 5.60


def stage3_solids(rng, tunnels, path, islands):
    """Place two blocks inside the hairpins and scatter the remaining blocks."""
    occupied = [t.envelope() for t in tunnels]
    solids = []
    for index, (width, length, height) in enumerate(STAGE3_SOLIDS):
        for _ in range(100):
            if index < len(islands):
                x, y = islands[index] + rng.uniform(-0.45, 0.45, 2)
            else:
                x, y = rng.uniform((-15.4, -10.1), (15.4, 10.1))
            block = LowBlock(float(x), float(y), width, length, height)
            if any(footprint_gap(block, other) < 1.20 for other in occupied):
                continue
            if ground_route_clearance(block, *path.T) < CAR_MIN_CLEARANCE_M + 0.03:
                continue
            occupied.append(block)
            solids.append(block)
            break
        else:
            return None
    return tuple(solids)


def sample_stage3_route(rng):
    """Connect three winding lanes with tangent semicircles and straight portals."""
    half_lane = 10.8
    lanes = np.array([-6.5, 0.0, 6.5]) + rng.uniform(-0.40, 0.40, 3)
    reflection = rng.choice((-1, 1), size=2)
    long_slots = set(rng.choice(5, 2, replace=False).tolist())
    short_slots = sorted(set(range(5)) - long_slots)
    # Each route uses both kinds of portal and bypasses at least one.
    bypass = {int(rng.choice(short_slots))}
    if rng.random() < 0.5:
        bypass.add(int(rng.choice(sorted(long_slots))))
    if rng.random() < 0.35:
        bypass.add(int(rng.choice(sorted(set(short_slots) - bypass))))

    portals = []
    segments = []
    islands = []
    slot = 0
    for lane_index, baseline in enumerate(lanes):
        direction = 1 if lane_index != 1 else -1
        centers = [-5.25, 5.25] if lane_index != 1 else [0.0]
        # Lane coordinates always increase in the current direction of travel.
        knots = [(-half_lane, baseline)]
        for center in centers:
            width = LONG_TUNNEL_M if slot in long_slots else TUNNEL_OUTER_SIZE_M[0]
            u = center + rng.uniform(-0.48, 0.48)
            straight = width / 2 + 0.55
            lane_offset = rng.uniform(-1.65, 1.65)
            if lane_index != 1 and width == LONG_TUNNEL_M:
                lane_offset *= 0.43
            y = baseline + lane_offset
            mode = "bypass" if slot in bypass else "through"
            if mode == "through":
                portal_y = y + rng.uniform(-0.09, 0.09)
            else:
                portal_y = y + rng.choice((-1, 1)) * rng.uniform(2.75, 3.45)
            px, py = reflection * (u * direction, portal_y)
            tunnel = Tunnel(float(px), float(py), width=width)
            if abs(py) + tunnel.outer_span / 2 > STAGE3_ARENA_M[1] / 2 - 0.35:
                return None
            if any(footprint_gap(tunnel.envelope(), t.envelope()) < 1.60 for t, _ in portals):
                return None
            portals.append((tunnel, mode))
            if lane_index == 1:
                knots.append((-7.0, baseline + rng.uniform(-1.70, 1.70)))
            knots.extend(((u - straight, y), (u + straight, y)))
            if lane_index == 1:
                knots.append((7.0, baseline + rng.uniform(-1.70, 1.70)))
            slot += 1
        knots.append((half_lane, baseline))
        for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
            u = np.linspace(0, 1, math.ceil((x1 - x0) / 0.02), endpoint=False)
            x = direction * (x0 + (x1 - x0) * u)
            y = y0 + (y1 - y0) * u**3 * (10 + u * (-15 + 6 * u))
            segments.append(np.column_stack((x, y)))
        if lane_index < 2:
            radius = (lanes[lane_index + 1] - baseline) / 2
            angle = np.linspace(0, math.pi, 600, endpoint=False)
            arc_x = direction * (half_lane + radius * np.sin(angle))
            arc_y = baseline + radius * (1 - np.cos(angle))
            segments.append(np.column_stack((arc_x, arc_y)))
            islands.append(reflection * (direction * half_lane, baseline + radius))

    segments.append([[half_lane, lanes[-1]]])
    path = np.vstack(segments) * reflection
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    steps = STAGE_DURATION_S[3] * CONTROL_HZ
    times = (np.arange(steps) + 0.5) * DT
    speed = 1.0 + rng.uniform(0.07, 0.14) * np.sin(
        rng.uniform(0.30, 0.72) * times + rng.uniform(-math.pi, math.pi))
    speed *= arc[-1] / (speed.sum() * DT)
    distances = np.r_[0.0, np.cumsum(speed * DT)]
    xy = np.column_stack([np.interp(distances, arc, axis) for axis in path.T])
    dx, dy = np.gradient(xy, axis=0).T
    yaw = np.unwrap(np.arctan2(dy, dx))
    yaw_rate = np.diff(yaw) / DT
    if np.max(abs(yaw_rate)) > 1.55:
        return None

    # Gazebo moves existing shapes at reset, so each slot must keep its dimensions.
    portals.sort(key=lambda item: item[0].width)
    tunnels, modes = zip(*portals)
    for tunnel, mode in portals:
        inside = ((np.abs(xy[:, 0] - tunnel.x) <= tunnel.width / 2) &
                  (np.abs(xy[:, 1] - tunnel.y) <= tunnel.inner_span / 2))
        visits = np.count_nonzero(inside & ~np.roll(inside, 1))
        if visits != int(mode == "through"):
            return None
    posts = [piece for tunnel in tunnels for piece in tunnel.components()
             if piece.base_z <= CAR_ROOF_Z_M]
    post_gap = min(ground_route_clearance(block, *path.T) for block in posts)
    if post_gap < CAR_MIN_CLEARANCE_M + 0.03:
        return None
    solids = stage3_solids(rng, tunnels, path, islands)
    if solids is None:
        return None
    clearance = min(post_gap, *(ground_route_clearance(block, *path.T) for block in solids))
    return GroundRoute(xy, yaw, speed, yaw_rate, clearance, solids, tunnels, modes)


def make_ground_route(stage: int, rng: np.random.Generator) -> GroundRoute:
    """Generate the seeded car motion and the corresponding obstacle layout."""
    if stage in (2, 3):
        sampler = sample_stage3_route if stage == 3 else sample_obstacle_route
        for _ in range(80):
            route = sampler(rng)
            if route is not None:
                return route
        raise RuntimeError("No feasible separated obstacle layout was sampled")
    seconds = STAGE_DURATION_S[stage]
    steps = seconds * CONTROL_HZ
    time = (np.arange(steps) + 0.5) * DT
    start = float(rng.uniform(-7.55, -7.35))
    side = int(rng.choice((-1, 1)))
    speed_phase = float(rng.uniform(-math.pi, math.pi))
    amplitude = float(rng.uniform(0.50, 1.10))
    wave_number = float(rng.uniform(0.50, 0.69))
    phase = float(rng.uniform(-math.pi, math.pi))
    center = float(rng.uniform(-0.65, 0.65))
    speed = float(rng.uniform(0.53, 0.63)) + 0.08 * np.sin(0.82 * time + speed_phase)

    def curve(x):
        angle = wave_number * x + phase
        derivative = -wave_number * np.sin(angle)
        return center + side * amplitude * np.cos(angle), side * amplitude * derivative

    grid_x = np.linspace(start, ARENA_SIZE_M[0] / 2 - CAR_BOUND_RADIUS_M, 8001)
    grid_y, _ = curve(grid_x)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(grid_x), np.diff(grid_y)))]
    travel = np.r_[0, np.cumsum(speed * DT)]
    if travel[-1] > arc[-1]:
        raise ValueError("Ground route would leave the field")
    x = np.interp(travel, arc, grid_x)
    y, tangent = curve(x)
    yaw = np.arctan(tangent)
    return GroundRoute(np.column_stack((x, y)), yaw, speed, np.diff(yaw) / DT, None)
