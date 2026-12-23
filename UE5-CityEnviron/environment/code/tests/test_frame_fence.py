import unittest

from simulation.frame_fence import FrameFence


class DummyWorld:
    def __init__(self, now=0):
        self.now = now
        self.actions = []

    def get_sim_time(self):
        return self.now

    def continue_for_sim_time(self, delta, wait_until_complete):
        self.actions.append((delta, wait_until_complete))
        self.now += delta


class DummyInbox:
    def __init__(self, error_at=None, wrong_stamp=False):
        self.waits = []
        self.error_at = error_at
        self.wrong_stamp = wrong_stamp

    def wait(self, when, timeout):
        self.waits.append((when, timeout))
        if len(self.waits) == self.error_at:
            raise TimeoutError("No RGB packet")
        return {"time_stamp": when + self.wrong_stamp}


class FrameFenceTests(unittest.TestCase):
    def test_four_internal_fences_only_one_returned_sample(self):
        w, r = DummyWorld(now=15_000_000), DummyInbox()
        packet = FrameFence().advance(w, r)
        self.assertEqual(w.actions, [(12_500_000, False)] * 4)
        self.assertEqual([x[0] for x in r.waits],
                         [27_500_000, 40_000_000, 52_500_000, 65_000_000])
        self.assertEqual(packet["time_stamp"], 65_000_000)

    def test_one_bad_substep_fails_closed(self):
        w, r = DummyWorld(), DummyInbox(error_at=2)
        with self.assertRaises(TimeoutError):
            FrameFence().advance(w, r)
        self.assertEqual(len(w.actions), 2)

    def test_wrong_stamp_rejected(self):
        w, r = DummyWorld(), DummyInbox(wrong_stamp=True)
        with self.assertRaises(RuntimeError):
            FrameFence().advance(w, r)
        self.assertEqual(len(w.actions), 1)

    def test_invalid_configuration_rejected(self):
        for cfg in ({"step_ns": 3}, {"capture_interval_ns": 12_500_000},
                    {"update_ns": 0}, {"timeout_s": float("nan")}):
            with self.assertRaises(ValueError):
                FrameFence(**cfg)
