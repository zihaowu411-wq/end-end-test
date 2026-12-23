"""Paper equations in SI units. R maps the tracker body frame to world axes."""
from dataclasses import dataclass
from math import atan, cos, sin
import numpy as np

from .config import BETA, DT, D_MIN, D_MAX, G, GAP, KC, KU, KV, MASS, MAX_RATE, REWARD_FOV, SCALE


def control(action):
    """Official environment action (wx, wy, wz, t) to physical (f, wx, wy, wz)."""
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("expected four finite actuator commands")
    if np.any(np.abs(a) > MAX_RATE):
        raise ValueError("official environment actions must lie in [-4,4]")
    return np.array([(5.0 * a[3] + 20.2) / 2, *a[:3]])


def distance_event(distance):
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("invalid relative distance")
    return "too_close" if distance < D_MIN else "too_far" if distance > D_MAX else ""


def penalty_vector(action):
    # UnrealTrackingEnv.step subtracts gravity from the *raw* 4th
    # environment command, not from the physical thrust in newtons.
    return np.asarray(action, dtype=float) - np.array([0., 0., 0., MASS * G / (MAX_RATE * 2.5)])


def rotation(q):
    """Unit quaternion in (w, x, y, z) order."""
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def multiply(p, q):
    return np.r_[p[0]*q[0] - p[1:] @ q[1:],
                 p[0]*q[1:] + q[0]*p[1:] + np.cross(p[1:], q[1:])]


@dataclass
class Flight:
    position: np.ndarray
    velocity: np.ndarray
    attitude: np.ndarray
    acceleration: np.ndarray

    @classmethod
    def stationary(cls, position, yaw):
        q = np.array([cos(yaw/2), 0., 0., sin(yaw/2)])
        return cls(np.array(position, dtype=float), np.zeros(3), q, np.zeros(3))

    def advance(self, u, dt=DT):
        """Exact zero-order hold for Eq. 1, including rotating thrust during the step."""
        omega_dt = np.asarray(u[1:]) * dt
        x, y, z = omega_dt
        K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        K2 = K @ K
        theta = np.linalg.norm(omega_dt)
        t2 = theta**2
        if theta < 0.02:  # avoid cancellation in the second integral
            a = 0.5 - t2/24 + t2**2/720
            b = 1/6 - t2/120 + t2**2/5040
            c = 1/24 - t2/720 + t2**2/40320
        else:
            a = (1 - cos(theta)) / t2
            b = (theta - sin(theta)) / theta**3
            c = (t2/2 + cos(theta) - 1) / theta**4
        # J and L are the first and second time integrals of exp([omega]x t).
        J = np.eye(3) + a*K + b*K2
        L = np.eye(3)/2 + b*K + c*K2
        force = rotation(self.attitude) * (u[0] / MASS)
        gravity = np.array([0., 0., G])
        self.position += dt*self.velocity + dt**2 * (force @ L[:, 2] - gravity/2)
        self.velocity += dt * (force @ J[:, 2] - gravity)
        dq = np.r_[cos(theta/2), omega_dt * np.sinc(theta/(2*np.pi))/2]
        q = multiply(self.attitude, dq)
        self.attitude = q / np.linalg.norm(q)
        self.acceleration = rotation(self.attitude)[:, 2] * (u[0] / MASS) - gravity

    def relative(self, target, velocity, acceleration):
        """Eq. 3 rotates world differences, not differences of rotating-frame samples."""
        return np.stack([target - self.position, velocity - self.velocity,
                         acceleration - self.acceleration]) @ rotation(self.attitude)


def reward(relative, action):
    """Official training branch, adapted C2 distances. See Eqs. 4–7. No occlusion gate, obstacle shaping, or extra terminal penalty."""
    y, v, _ = relative
    if distance_event(np.linalg.norm(y)):
        return -KC / SCALE
    rx = max(0., 1. - abs(y[0] - GAP))
    # With dr=2, rx is already zero where x=0 and y_i/x is singular.
    re = 0.
    if rx > 0.:
        ry, rz = (max(0., 1. - abs(2. / REWARD_FOV * atan(s / y[0]))) for s in y[1:])
        re = np.clip((rx * ry * rz) ** BETA, 0., 1.)
    speed, effort = np.linalg.norm(v), np.linalg.norm(penalty_vector(action))
    return float((re - KV * speed/(1+speed) - KU * effort/(1+effort)) * SCALE)
