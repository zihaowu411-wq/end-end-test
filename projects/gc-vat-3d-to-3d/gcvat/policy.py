"""Deterministic, actor-only inference. Only image tensors and GRU memory enter."""
import torch
from torch import nn

from .official import RVAT_Backbone
from .protocol import ACTIONS


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor0 = RVAT_Backbone.GRU(RVAT_Backbone.CN(3))
        self.actor1 = RVAT_Backbone.FC(len(ACTIONS), .01)

    predict_action = RVAT_Backbone.predict_action

    @torch.no_grad()
    def choose(self, frame, hidden):
        image = torch.as_tensor(frame, dtype=torch.float32).unsqueeze(0)
        action, hidden = self.predict_action(image, hidden, torch.zeros(1))
        if not torch.isfinite(hidden).all():
            raise FloatingPointError("Nonfinite inference state")
        return action.item(), hidden


def load_actor(path):
    policy = Actor()
    weights = torch.load(path, weights_only=True, map_location="cpu")
    policy.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(x).all() for x in policy.parameters()):
        raise FloatingPointError("Nonfinite policy parameters")
    return policy.eval()


@torch.no_grad()
def smoke_reload(agent, obs, path):
    weights = torch.load(path, weights_only=True, map_location=agent.device)
    actor = Actor().to(agent.device).eval()
    actor.load_state_dict({k: v for k, v in weights.items() if k.startswith("actor")}, strict=True)
    h = torch.zeros(len(obs), 256, device=agent.device)
    mask = torch.zeros(len(obs), device=agent.device)
    for _ in range(2):
        expected, state = agent.model.predict_action(obs, h, mask)
        actual, h = actor.predict_action(obs, h, mask)
        if not torch.equal(actual, expected) or not torch.allclose(h, state):
            raise RuntimeError("Actor-only reload changed inference")
