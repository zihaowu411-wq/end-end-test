"""Check the two stage-2 geometries without starting Gazebo or training."""
import unittest

import numpy as np

from corridors import altitude_for, new_route
from scene import CAR_ROOF_Z_M, DRONE_ALTITUDE_M, ground_route_clearance


class CourseGeometryTest(unittest.TestCase):
    def test_altitudes(self):
        self.assertEqual(altitude_for("2N"), 3.80)
        self.assertEqual(altitude_for("2N-rear"), 4.80)
        for stage in (1, 2, 3, "2R", "3A", "3B", "3C"):
            self.assertEqual(altitude_for(stage), DRONE_ALTITUDE_M)

    def test_paired_layout_and_passage(self):
        for seed in range(40000, 40032):
            with self.subTest(seed=seed):
                a, b = (np.random.default_rng(seed) for _ in range(2))
                original = new_route("2R", a)
                narrow = new_route("2N", b)
                self.assertEqual(a.random(), b.random())  # same random reset
                np.testing.assert_array_equal(original.xy, narrow.xy)
                np.testing.assert_array_equal(original.yaw, narrow.yaw)
                self.assertEqual(original.solids, narrow.solids)
                self.assertEqual(original.tunnel_modes, narrow.tunnel_modes)
                self.assertEqual(len(narrow.tunnels), 3)
                for old, new in zip(original.tunnels, narrow.tunnels):
                    np.testing.assert_array_equal(old.membership(original.xy),
                                                  new.membership(narrow.xy))
                    self.assertEqual(old.width, new.width)
                    left, right, roof = new.components()
                    self.assertAlmostEqual(roof.length, 2.36)
                    self.assertAlmostEqual(roof.length - left.length - right.length, 2.)
                    self.assertAlmostEqual(roof.top, 1.10)
                    center = new.line.mean(axis=0)
                    normal = np.array([-new.u[0, 1], new.u[0, 0]])
                    for sign in (-1, 1):
                        points = center + sign * np.array([[.99], [1.01]]) * normal
                        self.assertEqual(new.membership(points).tolist(), [True, False])
                        self.assertEqual([new.contains_ground_center(*p) for p in points],
                                         [True, False])
                        self.assertEqual(old.membership(points).tolist(), [True, True])
                blocks = [*narrow.solids, *(p for t in narrow.tunnels
                          for p in t.components() if p.base_z <= CAR_ROOF_Z_M)]
                gap = min(ground_route_clearance(p, *narrow.xy.T) for p in blocks)
                self.assertGreaterEqual(gap, .16)
                self.assertAlmostEqual(narrow.minimum_clearance, gap)


if __name__ == "__main__":
    unittest.main()
