"""Frozen-source visual feature extractor and V1.2 RecurrentPPO settings.

The caller must validate environment and run gates before creating any run.
"""
from dataclasses import dataclass

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class FollowingCNN(BaseFeaturesExtractor):
    """Original feature topology from frozen Gazebo tracking source 92cf323."""

    def __init__(self, observation_space, features_dim=96):
        if observation_space.shape != (3, 144, 256):
            raise ValueError("Expected the RGB-only CHW sensor observation")
        if features_dim != 96:
            raise ValueError("V1.2 uses exactly 96 visual features")
        super().__init__(observation_space,features_dim)
        self.network = nn.Sequential(
            nn.Conv2d(3,16,kernel_size=5,stride=2), nn.ReLU(),
            nn.Conv2d(16,24,kernel_size=3,stride=2), nn.ReLU(),
            nn.Conv2d(24,32,kernel_size=3,stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,8)),
            nn.Flatten(), nn.Linear(32*4*8,96), nn.ReLU(),
        )

    def forward(self, observation):
        return self.network(observation)


@dataclass(frozen=True)
class StageBPPOPlan:
    environments: int
    seed: int = 17

    def __post_init__(self):
        if self.environments not in (4,8) or type(self.environments) is not int:
            raise ValueError("V1.2 selects four or eight validated parallel environments")
        if self.seed!=17:
            raise ValueError("V1.2 frozen first-run seed is 17")

    @property
    def steps_per_env(self):
        return 2048//self.environments

    @property
    def planned_steps(self):
        return 512*2048

    def algorithm_kwargs(self):
        return dict(
            n_steps=self.steps_per_env,
            batch_size=64,
            n_epochs=5,
            learning_rate=1e-4,
            gamma=.99698944,
            gae_lambda=.98472980,
            clip_range=.2,
            target_kl=.035,
            ent_coef=.005,
            policy_kwargs=dict(features_extractor_class=FollowingCNN,
                               lstm_hidden_size=96,
                               net_arch=dict(pi=[64],vf=[64]),
                               log_std_init=-1.15),
            device="cuda",
            seed=self.seed,
        )
