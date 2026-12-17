"""Offline checks only. No neural net, inference, training or simulator startup."""
import ast
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gcvat.archive import CORE_SHA, PROJECT, SOURCE, SOURCE_SHA, reference, verify
from gcvat.environment import GCControl, Straight
from gcvat.metrics import compare, rank, score, summary
from gcvat.parallel import SwitchStage, Workers
from gcvat.protocol import (ACTIONS, ALPHA, CLIP, Curriculum, FORMAL, FOV_TAN, PPO,
                            VALIDATION, ROLLOUT, command, reward)


class OfflineTests(unittest.TestCase):
    def test_pins(self):
        verify(SOURCE, SOURCE_SHA)
        verify(PROJECT / "gcvat/official.py", CORE_SHA)
        for directory in (PROJECT, PROJECT / "gcvat"):
            for f in directory.glob("*.py"):
                ast.parse(f.read_bytes(), feature_version=(3, 10))

    def test_nine_distinct_signed_actions(self):
        self.assertEqual(PPO["action_dim"], 9)
        self.assertEqual(len(set(ACTIONS)), 9)
        for i in (0, 2, 4, 7):
            self.assertEqual(command(i), tuple(-x for x in command(i+1)))
        self.assertEqual(command(6), (0., 0., 0., 0.))
        self.assertEqual(command(1)[0], -1.5)
        self.assertEqual(command(7)[3], .8)
        for bad in (-1, 9, 2.5, True):
            with self.assertRaises(ValueError):
                command(bad)

    def test_drive_bypasses_nonnegative_decoder(self):
        # Exercise the command adapter only; no simulator, motion or PPO.
        class Spy(GCControl):
            target, pursuer = object(), object()
            elapsed, duration, stage, target_vertical_speed = 0, 1000, "A", 0.

            def target_command(self):
                return .75, 0.

            def drive(self, who, speed, yaw, lateral=0.):
                if who is self.pursuer:
                    self.sent = (speed, lateral, yaw)

            def advance_motion(self):
                return None, None, False

            def measure(self, *args):
                return {"valid": False, "visible": False}

            def camera_projection(self, *args):
                return 2., 0., 0.

            def outside(self, *args):
                return False

            def observation(self):
                return None

        env = Spy()
        with patch("gcvat.environment.observation", return_value=None):
            for i in range(9):
                _, r, term, timeout, _ = env.step(i)
                self.assertEqual((*env.sent, env.pursuer_vertical_speed), ACTIONS[i])
                self.assertAlmostEqual(r, math.tanh(4))
                self.assertFalse(term or timeout)

    def test_clipped_normalization(self):
        self.assertAlmostEqual(reward(1., 0., 0.), math.tanh(ALPHA))
        self.assertAlmostEqual(reward(1., math.atan(FOV_TAN*.25), 0.), .786688268414197)
        for x in (-.35, .35):
            for d in (.2, 5.):
                self.assertAlmostEqual(reward(d, math.atan(x*FOV_TAN), 0.), math.tanh(.5))
                self.assertAlmostEqual(reward(d, 0., math.atan(x*FOV_TAN*144/256)), math.tanh(.5))
        for d in (0., -1.):
            self.assertEqual(reward(d, 0., 0.), 0.)
        for x in (CLIP, .71, 1.3):
            self.assertAlmostEqual(reward(1., math.atan(FOV_TAN*x), 0.), 0.)
        with self.assertRaises(FloatingPointError):
            reward(1., math.nan, 0.)

    def test_first_stage(self):
        stage = Straight()
        stage.spawn_z, stage.duration = 3., 240
        z = stage.sample_target_altitudes(np.random.default_rng(17))
        self.assertEqual(len(z), 241)
        self.assertTrue(np.all(z == 3.))
        speed, yaw = stage.target_command()
        self.assertTrue(.7 <= speed <= .8)
        self.assertEqual(yaw, 0.)

    def test_gate_counts_zeros_and_equality(self):
        gate = Curriculum(.4)
        self.assertFalse(gate.observe([0., 0.]))
        self.assertTrue(gate.observe([.8, .8]))
        self.assertEqual(gate.count, 4)
        self.assertAlmostEqual(gate.mean, .4)
        for bad in (0., -1., math.nan, math.tanh(ALPHA)):
            with self.assertRaises(ValueError):
                Curriculum(bad)

    def test_gate_discards_only_incomplete_batch(self):
        for before in (ROLLOUT-1, ROLLOUT+7):
            gate = Curriculum(.5, before, .5*before-.1)
            pool = Workers.__new__(Workers)
            pipe = SimpleNamespace(send=lambda x: None)
            pool.members = [(pipe, None)]
            pool.gate, pool.steps, pool.size = gate, before, 1
            pool.stats, pool.switch = np.zeros(5), False
            pool._receive = lambda _: (np.zeros(1), .9, False, False, False, False)
            if before == ROLLOUT-1:
                pool.step([6])
            else:
                with self.assertRaises(SwitchStage):
                    pool.step([6])
            self.assertTrue(pool.switch)
            self.assertEqual(pool.gate.count, before + 1)

    def test_plan_denominator_and_failure(self):
        f = dict(route_mode="weave", episode_duration_steps=1920,
                 route_checkpoints_reached=0, time=.05, x=0., y=0., z=3., visible=True,
                 distance=1.5, collision=True, valid=False, target_crossing=False,
                 target_first_crossing_direction=1)
        row = score(99999, [f])
        self.assertFalse(row["success_at_95_percent"])
        self.assertEqual(row["visible"], 1/1920)
        self.assertEqual(row["valid"], 0)
        f.update(collision=False, z=4.71)
        self.assertEqual(score(0, [f])["end_reason"], "above_altitude_limit")
        f.update(z=3., x=-20.51)
        self.assertEqual(score(0, [f])["end_reason"], "horizontal_boundary")
        f.update(x=0., valid=True)
        with self.assertRaises(ValueError):
            score(0, [f])
        rows = [dict(f, time=i/20, route_checkpoints_reached=min(4, i),
                     valid=i <= 1824, visible=i <= 1824) for i in range(1,1921)]
        self.assertTrue(score(0, rows)["success_at_95_percent"])
        rows[1823].update(valid=False, visible=False)
        self.assertFalse(score(0, rows)["success_at_95_percent"])

    def test_frozen_records_and_pairing(self):
        old = reference()
        self.assertFalse(set(VALIDATION).intersection(FORMAL))
        self.assertEqual(summary(old_with_bounds(old))["successes"], 99)
        self.assertAlmostEqual(summary(old_with_bounds(old))["valid_rate"], .9961054166666666)
        self.assertEqual(compare(old, old)["success_delta_pp"], 0)
        bad = deepcopy(old)
        bad[0]["target_crossings"].pop()
        for altered in (bad, old[:-1], old[::-1]):
            with self.assertRaises(ValueError):
                compare(altered, old)

    def test_tiebreak(self):
        s = dict(successes=4, valid_rate=.81, safe_full_routes=7, visible_rate=.98)
        rows = [dict(summary=s, steps=i) for i in (350000, 175000)]
        self.assertEqual(max(rows, key=rank)["steps"], 175000)


def old_with_bounds(rows):
    return [dict(r, horizontal_breach=r["end_reason"] == "horizontal_boundary") for r in rows]


if __name__ == "__main__":
    unittest.main()
