"""Geometry, clock and scoring. No simulator, network, or checkpoint imports."""
from dataclasses import dataclass
import math
from numbers import Integral

HEIGHT, WIDTH, HZ = 144, 256, 20
FOV_TAN = math.tan(math.radians(35))
CLIP = 0.70
ALPHA = 4.0
# Physical axes in Gazebo: body forward, body left, yaw rate, world up.
# The signs of the original seven commands are retained. No ordinal remapping.
ACTIONS = (
    (1.5, 0., 0., 0.), (-1.5, 0., 0., 0.),
    (0., 1., 0., 0.), (0., -1., 0., 0.),
    (0., 0., 1.5, 0.), (0., 0., -1.5, 0.),
    (0., 0., 0., 0.), (0., 0., 0., .8), (0., 0., 0., -.8),
)
TRAIN_SEED = 17
VALIDATION = tuple(range(81000, 81008))
FORMAL = tuple(range(28400, 28500))
WORKERS, ROLLOUT = 8, 256
C2_BUDGET, SIMPLE_CAP = 1_048_576, 2637824
SAVE_ROUNDS = 100
PPO = dict(input_channels=3, action_dim=len(ACTIONS), num_steps=ROLLOUT,
           num_minibatches=1, K_epochs=5, lr=3e-4, gamma=.9, lamda=.95,
           epsilon=.2, entropy_coef=.01, max_grad_norm=.5)


def command(index):
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(ACTIONS):
        raise ValueError(f"Invalid action {index!r}")
    return ACTIONS[index]


def reward(depth, bearing, elevation):
    """Camera angles are radians; normalize against the clipped rectangle like the C++ code."""
    if not all(math.isfinite(x) for x in (depth, bearing, elevation)):
        raise FloatingPointError("Invalid camera geometry")
    if depth <= 0 or max(abs(bearing), abs(elevation)) >= math.pi / 2:
        return 0.
    # On a target-depth plane the center-ray/rectangle ratio is the infinity norm.
    x = abs(math.tan(bearing)) / FOV_TAN
    y = abs(math.tan(elevation)) / (FOV_TAN * HEIGHT / WIDTH)
    proximity = max(0., 1. - max(x, y) / CLIP)
    return math.tanh(ALPHA * proximity**3)


@dataclass
class Curriculum:
    """Algorithm 1. Count all valid interactions in B, including zero rewards."""
    eta: float
    count: int = 0
    total: float = 0.

    def __post_init__(self):
        if not 0 < self.eta < math.tanh(ALPHA):
            raise ValueError("Choose 0 < eta < tanh(4) before training")
        if self.count < 0 or not 0 <= self.total <= self.count:
            raise ValueError("Bad curriculum state")

    @property
    def mean(self):
        return self.total / self.count if self.count else 0.

    def observe(self, rewards):
        values = tuple(map(float, rewards))
        if not values or not all(0 <= v <= 1 for v in values):
            raise ValueError("Invalid raw rewards")
        self.total += math.fsum(values)
        self.count += len(values)
        return self.mean >= self.eta

STAGES = ("B", "C1", "C2")
LIMITS = {'B': 512, 'C1': 776, 'C2': 512}
RUN_KEY = 'bcc8-fde097a93ee0'
