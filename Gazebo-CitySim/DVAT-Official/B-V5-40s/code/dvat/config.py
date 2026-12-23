"""Fixed protocol. See README for the source of each group of constants."""
from pathlib import Path
from math import pi

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "3d-to-3d"
SOURCE = ARCHIVE / "source/gazebo-tracking-92cf323.zip"
SOURCE_SHA = "3119884796a9b69784a7784e86e57892c08274f779205d5b9e05c0d5639ed710"
REFERENCE = ARCHIVE / "closeout/evaluations/c2-round-173-evaluation.json"
REFERENCE_SHA = "1e3fa1b5f12fff8030318b64549fd91d3eed558d928268e064ad4b117fe9f32b"
FIRST_SEED, LAST_SEED = 28400, 28499
WIDTH, HEIGHT, HZ = 224, 224, 20
DT = 1.0 / HZ
GAP = 2.0  # frozen C2 desired tracking distance
PROTOCOL = "D-VAT-Official-B-CitySim-VisualParity-20261222"
OFFICIAL_REVISION = "b08161a6e169da635aa9aa33058dd4d4c81b6990"
D_MAX = 5.5  # C2 adaptation of the upstream 3 m cutoff
SCALE = 400 / 800  # fixed 40s / 0.05s reference; not the variable C2 route horizon
LEARN_STEPS = 10_000
STAGES = ("B",)

# Equations 1–7 and Table I. Order follows Fig. 2: f, wx, wy, wz.
MASS, G = 1.0, 9.8
THRUST = (0.1, 20.1)
MAX_RATE = 4.0
REWARD_FOV = pi / 2
BETA, KV, KU, KC, D_MIN = 1.0 / 3, 0.4, 0.4, 10.0, 0.3
FRAMES = 3
ACTOR = (512, 512, 512)
CRITIC = (512, 512)
ENV_COUNT = 6
SAC_PARAMS = dict(
    learning_rate=3e-4, gamma=0.99, batch_size=64,
    buffer_size=10_000, train_freq=8,
    learning_starts=100, gradient_steps=1, tau=0.005,
    ent_coef="auto", target_entropy="auto", target_update_interval=1,
)
