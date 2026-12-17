"""Asymmetric SAC. Policy and Q functions have disjoint observation spaces."""
import torch
from torch import nn
from stable_baselines3 import SAC
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy
from torchvision.models import resnet18, ResNet18_Weights

from .config import ACTOR, CRITIC, FRAMES, SAC_PARAMS, PROTOCOL


class Vision(BaseFeaturesExtractor):
    def __init__(self, space):
        super().__init__(space, features_dim=FRAMES * 512)
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def initialize_imagenet(self):
        # Called once for a fresh run. Loading a local checkpoint works offline.
        weights = ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
        self.encoder.load_state_dict({k: v for k, v in weights.items() if not k.startswith("fc.")})

    def forward(self, frames):
        # B x H x 3 x 144 x 256 -> B x (H*512), shared weights across time.
        images = frames.flatten(0, 1).float() / 255.
        features = self.encoder((images - self.mean) / self.std)
        return features.reshape(frames.shape[0], self.features_dim)


class RGBActor(Actor):
    def get_action_dist_params(self, obs):
        frames = obs["rgb"] if isinstance(obs, dict) else obs
        return super().get_action_dist_params(frames)


class StateCritic(ContinuousCritic):
    def forward(self, obs, actions):
        # SB3 stores tanh actions; the actor and Q targets use those same units.
        return super().forward(obs["relative"], actions)

    def q1_forward(self, obs, actions):
        return super().q1_forward(obs["relative"], actions)


class AsymmetricPolicy(SACPolicy):
    def make_actor(self, features_extractor=None):
        rgb = self.observation_space["rgb"]
        kwargs = dict(self.actor_kwargs, observation_space=rgb,
                      features_extractor=Vision(rgb), features_dim=FRAMES * 512)
        return RGBActor(**kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        state = self.observation_space["relative"]
        kwargs = dict(self.critic_kwargs, observation_space=state,
                      features_extractor=FlattenExtractor(state), features_dim=9)
        return StateCritic(**kwargs).to(self.device)


def build(env, device, seed, *, pretrained=True, **overrides):
    params = {**SAC_PARAMS, **overrides}
    policy_kwargs = dict(net_arch=dict(pi=list(ACTOR), qf=list(CRITIC)),
                         share_features_extractor=False, normalize_images=False, n_critics=2)
    model = SAC(AsymmetricPolicy, env, device=device, seed=seed,
                policy_kwargs=policy_kwargs, verbose=1, **params)
    if pretrained:
        model.actor.features_extractor.initialize_imagenet()
    return model


def load_actor(path, env, device):
    # No Q networks, replay, target truth, or network connection at deployment.
    space = env.observation_space["rgb"]
    actor = RGBActor(space, env.action_space, list(ACTOR), Vision(space),
                     FRAMES * 512, normalize_images=False)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved.get("protocol") != PROTOCOL:
        raise ValueError("Wrong actor format or old Paper checkpoint")
    actor.load_state_dict(saved["actor"])
    return actor.to(device).eval()


@torch.inference_mode()
def infer(actor, rgb):
    frames = torch.as_tensor(rgb, device=actor.device).unsqueeze(0)
    return actor.unscale_action(actor(frames, deterministic=True)[0].cpu().numpy())
