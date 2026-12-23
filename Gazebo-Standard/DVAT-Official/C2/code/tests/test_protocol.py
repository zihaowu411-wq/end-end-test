"""Run on the server. No Gazebo process or trained model is needed for these tests."""
import math

import numpy as np
import pytest

from dvat.archive import reference, unpack
from dvat.metrics import score, summarize, paired
from dvat.physics import control, Flight, rotation, reward


def test_motion():
    np.testing.assert_allclose(control([-4]*4), [.1, -4, -4, -4])
    np.testing.assert_allclose(control([4]*4), [20.1, 4, 4, 4])
    flight = Flight.stationary([0, 0, 3], math.pi/2)
    for _ in range(200):
        flight.advance(control([0, 0, 0, -.12]))
    np.testing.assert_allclose(flight.position, [0, 0, 3], atol=1e-10)
    rel = flight.relative(np.array([0, 2, 3]), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(rel[0], [2, 0, 0], atol=1e-10)
    flight.advance([9.8, 0, 2, 0], dt=.5)
    # Integrate g*sin(2t) along body-forward (world y at reset).
    assert flight.velocity[1] == pytest.approx(4.9*(1-math.cos(1)))
    assert flight.position[1] == pytest.approx(2.45*(1-math.sin(1)))
    R = rotation(flight.attitude)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)


def test_reward():
    rel = np.zeros((3, 3))
    rel[0, 0] = 2
    u = np.array([0, 0, 0, -.12])
    assert reward(rel, u) == pytest.approx(.5*(1-.4*1.1/2.1))
    rel[1, 2] = 1
    rel[0, 1] = 2*math.tan(math.pi/8)
    assert reward(rel, u) == pytest.approx(.5*(.5**(1/3) - .2 - .4*1.1/2.1))
    rel[0] = [.3, 0, 0]
    assert reward(rel, u) == pytest.approx(.5*(-.2 - .4*1.1/2.1))
    rel[0] = [0, 2, 0]
    assert reward(rel, u) == pytest.approx(.5*(-.2 - .4*1.1/2.1))


def test_archive_and_score(tmp_path):
    engine = unpack(tmp_path)
    assert (engine / "visual-tracking/assets/x3/model.sdf").is_file()
    ref = reference()
    for row in ref["results"]:
        assert score(row).items() <= row.items()
    stats = summarize(ref["results"])
    assert stats["successes"] == 99
    assert stats["valid_rate"] == pytest.approx(ref["valid_rate"])
    assert stats["collisions"] == 1
    assert paired(ref["results"], ref["results"])["lost"] == []


def test_status_after_final_report(tmp_path):
    import json
    from direct_c2 import dump, finalize
    dump(tmp_path/"selection.json", {"sha256": "test"})
    panel = tmp_path/"paired-c2"
    panel.mkdir()
    report = dict(actor_sha256="test", stage="C2", episodes=100, reference_panel=True,
                  results=[dict(seed=i) for i in range(28400, 28500)])
    dump(panel/"report.json", report)
    finalize(tmp_path)
    status = json.loads((tmp_path/"status.json").read_text())
    assert status["stage"] == "complete" and status["task_stage"] == "C2"
    report["results"].pop()
    dump(panel/"report.json", report)
    with pytest.raises(ValueError):
        finalize(tmp_path)


def test_policy_isolation():
    import gymnasium as gym
    import torch
    from gymnasium.spaces import Box, Dict
    from dvat.policy import build, infer

    class Shapes(gym.Env):
        observation_space = Dict({"rgb": Box(0, 255, (3, 3, 144, 256), np.uint8),
                                  "relative": Box(-np.inf, np.inf, (9,), np.float32)})
        action_space = Box(-4., 4., (4,), np.float32)

    model = build(Shapes(), "cpu", 17, pretrained=False, buffer_size=8)
    model.policy.set_training_mode(False)
    rgb, state = torch.zeros(1, 3, 3, 144, 256), torch.zeros(1, 9)
    with torch.no_grad():
        a = model.actor(rgb, deterministic=True)
        b = model.actor(dict(rgb=rgb, relative=state+100), deterministic=True)
        torch.testing.assert_close(a, b)
        np.testing.assert_allclose(infer(model.actor, rgb[0].numpy()), a[0].numpy()*4, atol=1e-6)
        captured = []
        hook = model.critic.q_networks[0][0].register_forward_pre_hook(
            lambda m, args: captured.append(args[0].detach().clone()))
        probe = torch.tensor([[1., -.6, .2, -1.]])
        q = model.critic(dict(relative=state), probe)
        hook.remove()
        torch.testing.assert_close(captured[0], torch.cat((state, probe), dim=1))
        assert len(q) == 2 and all(x.shape == (1, 1) for x in q)
        assert a.shape == (1, 4) and a.abs().max() <= 1
    assert [x.out_features for x in model.actor.latent_pi
            if isinstance(x, torch.nn.Linear)] == [512]*3
    assert [x.out_features for x in model.critic.q_networks[0]
            if isinstance(x, torch.nn.Linear)] == [512, 512, 1]


def test_frozen_layouts(tmp_path, monkeypatch):
    # Generate geometry, without any policy rollout or test score.
    engine = unpack(tmp_path)
    monkeypatch.syspath_prepend(str(engine / "visual-tracking"))
    from multi_pillar_env import FreeFlightC2QuadTracking
    from tracking_env import DT
    env = object.__new__(FreeFlightC2QuadTracking)
    env.c2_route, env.target_gap_m = "mixed", 2.
    env.transverse_clearance_shaping = env.remove_pillar = False
    for row in reference()["results"]:
        rng = np.random.default_rng(row["seed"])
        # Same draws as the preamble of GazeboTracking.reset in 92cf323.
        rng.uniform(.60, .95, 4)
        rng.choice([-1, 1])
        rng.uniform(.11, .20)
        env.c2_layout(rng)
        z = env.sample_target_altitudes(rng)
        assert env.layout.kind == row["route_mode"]
        assert env.duration == row["horizon_steps"]
        assert env.first_crossing_direction == row["target_first_crossing_direction"]
        assert len(env.crossing_steps) == 4
        for k, event in zip(env.crossing_steps, row["target_crossings"]):
            assert k*DT == pytest.approx(event["time_s"])
            assert z[k] == pytest.approx(event["altitude_m"])
            assert (z[k]-z[k-1])/DT == pytest.approx(event["vertical_speed_mps"], abs=1e-7)
