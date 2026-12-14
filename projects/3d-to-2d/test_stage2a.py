"""RGB straight and curved tunnels: separate projected reward from measurable, visible tracking."""
import math
import unittest
import numpy as np
from corridors import (STAGE_2A, STAGE_2B, STAGE_3A_RGB, STAGE_3B_RGB, REAR_STAGE, REAR_MIN_GAP_M, SECONDS, new_route,
                       altitude_for, opening_for)
from ground_tracking_env import (GroundVehicleTracking, Pose, optical_lead_m, rear_start,
                                 CAR_CHASSIS_Z_M, ROOF_BACK_M, shifted)


class ShortTunnelTest(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(altitude_for(STAGE_2A), 4.80)
        self.assertEqual(opening_for(STAGE_2A), 1.)
        self.assertEqual(SECONDS[STAGE_2A], 25)
        old = new_route(REAR_STAGE, np.random.default_rng(40000))
        self.assertEqual([t.width for t in old.tunnels], [1.2,1.6,2.0])
        traversals = set()
        for seed in range(40000,40100):
            r = new_route(STAGE_2A, np.random.default_rng(seed))
            self.assertTrue(r.solids)
            self.assertEqual(len(r.xy), 501)
            self.assertGreaterEqual(r.minimum_clearance, REAR_MIN_GAP_M)
            self.assertEqual([t.width for t in r.tunnels], [1.2,1.4,1.6])
            traversals.add(r.tunnel_modes.count('through'))
            for t, mode in zip(r.tunnels, r.tunnel_modes):
                self.assertEqual(t.centers[0].length, 1.)
                self.assertEqual(bool(t.membership(r.xy).any()), mode == 'through')
        self.assertEqual(traversals, {1,2})

    def test_stage2b_layout(self):
        self.assertEqual(altitude_for(STAGE_2B), altitude_for(STAGE_2A))
        self.assertEqual(opening_for(STAGE_2B), 1.)
        self.assertEqual(SECONDS[STAGE_2B], 25)
        visited = set()
        counts = set()
        for seed in range(41000, 41100):
            route = new_route(STAGE_2B, np.random.default_rng(seed))
            self.assertEqual(len(route.solids), 7)
            self.assertEqual(len(route.xy), 501)
            self.assertGreaterEqual(route.minimum_clearance, REAR_MIN_GAP_M)
            self.assertEqual(tuple(t.width for t in route.tunnels), (1.6, 1.8, 2.0))
            counts.add(route.tunnel_modes.count('through'))
            for t, mode in zip(route.tunnels, route.tunnel_modes):
                self.assertEqual(t.centers[0].length, 1.)
                inside = t.membership(route.xy)
                self.assertEqual(np.count_nonzero(inside & ~np.roll(inside, 1)), int(mode == 'through'))
                if inside.any():
                    visited.add(t.width)
        self.assertEqual(visited, set((1.6, 1.8, 2.0)))
        self.assertEqual(counts, {1, 2})

    def test_stage3a_rgb_layout(self):
        self.assertEqual(altitude_for(STAGE_3A_RGB), altitude_for(STAGE_2A))
        self.assertEqual(opening_for(STAGE_3A_RGB), 1.)
        self.assertEqual(SECONDS[STAGE_3A_RGB], 25)
        visited = set()
        counts = set()
        for seed in range(42000, 42100):
            route = new_route(STAGE_3A_RGB, np.random.default_rng(seed))
            self.assertEqual(len(route.solids), 7)
            self.assertEqual(len(route.xy), 501)
            self.assertGreaterEqual(route.minimum_clearance, REAR_MIN_GAP_M)
            self.assertEqual(tuple(t.width for t in route.tunnels), (2.0, 3.0, 4.0))
            counts.add(route.tunnel_modes.count('through'))
            for t, mode in zip(route.tunnels, route.tunnel_modes):
                self.assertEqual(t.centers[0].length, 1.)
                self.assertEqual(t.kind, "line")
                inside = t.membership(route.xy)
                self.assertEqual(np.count_nonzero(inside & ~np.roll(inside, 1)), int(mode == 'through'))
                if inside.any():
                    visited.add(t.width)
        self.assertEqual(visited, set((2.0, 3.0, 4.0)))
        self.assertEqual(counts, {1, 2})

    def test_projection_reward_and_independent_los(self):
        for stage in (STAGE_2A, STAGE_2B, STAGE_3A_RGB, STAGE_3B_RGB):
            with self.subTest(stage=stage):
                self.check_projected_reward(stage)

    def check_projected_reward(self, stage):
        env = object.__new__(GroundVehicleTracking)
        r = new_route(stage, np.random.default_rng(40095))
        h = altitude_for(stage)
        lead = optical_lead_m(h)
        k = r.tunnel_modes.index('through')
        t = r.tunnels[k]
        # The car is at the midpoint, so align it with the local tangent.
        center_direction = t.u[0]+t.u[-1]
        a = math.atan2(center_direction[1], center_direction[0])
        car = Pose(t.x,t.y,a,CAR_CHASSIS_Z_M)
        start = rear_start(car,lead,h,0.,0.)
        env.__dict__.update(route=r,duration=500,arena_size=(30.,30.),spawn_z=h,
                            nominal_lead_m=lead,task_stage=stage,rear_follow=True,
                            portal_ids=[k],elapsed=0,image_stamp=0,sim_stamp=0)
        env.set_obstacles(r)
        def score(err=0., yaw=0., crash=False, prev=None):
            env.previous_velocity = prev
            pos = Pose(*shifted(start.x,start.y,a,-err),a+yaw,h)
            d = env.measure_ground(pos,car,crash)
            value = env.course_reward(d,[0.,0.],env.base_reward(d))
            self.assertFalse(d['geometric_reward_active'])
            return value,d
        v, hidden = score()
        self.assertAlmostEqual(v,1.)
        self.assertTrue(hidden['reward_valid'])
        self.assertFalse(hidden['clear_los'] or hidden['visible_los'] or hidden['tracked_los'])
        self.assertAlmostEqual(score(prev=(.30,0.))[0],.90)
        self.assertAlmostEqual(score(yaw=math.pi)[0],-.15)
        self.assertAlmostEqual(score(crash=True,prev=(.30,0.))[0],-5.)
        self.assertGreater(score(err=.699)[0]-score(err=.701)[0],.349)
        self.assertLess(score(yaw=.3)[0],v)
        filtered = score(err=.45,yaw=.3)[0]
        env.obstacles = ()
        w, seen = score()
        self.assertTrue(seen['tracked_los'])
        self.assertAlmostEqual(w,v)
        self.assertAlmostEqual(score(err=.45,yaw=.3)[0],filtered)

    def test_stage3b_arc_layout(self):
        from corridors import ARC_SECTIONS, ARC_ANGLE_RAD
        self.assertEqual(SECONDS[STAGE_3B_RGB], 25)
        self.assertEqual(altitude_for(STAGE_3B_RGB), 4.8)
        self.assertEqual(opening_for(STAGE_3B_RGB), 1.)
        bends, counts = set(), set()
        signature = None
        for seed in range(44000, 44100):
            route = new_route(STAGE_3B_RGB, np.random.default_rng(seed))
            self.assertEqual((len(route.xy), len(route.solids)), (501, 7))
            self.assertGreaterEqual(route.minimum_clearance, REAR_MIN_GAP_M)
            self.assertLessEqual(max(abs(route.yaw_rate)), 1.55)
            self.assertEqual(tuple(t.width for t in route.tunnels), (2., 3., 4.))
            counts.add(route.tunnel_modes.count('through'))
            dimensions = [(b.width,b.length,b.height,b.base_z)
                          for t in route.tunnels for b in t.components()]
            if signature is None:
                signature = dimensions
            self.assertEqual(dimensions, signature)
            for t, mode in zip(route.tunnels, route.tunnel_modes):
                self.assertEqual((t.kind, len(t.u)), ('arc', ARC_SECTIONS))
                self.assertTrue(all(b.length == 1. for b in t.centers))
                # Both roof edges must be covered at each join.
                roofs=t.components()[2::3]
                for i,pt in enumerate(t.line[1:-1]):
                    direction = t.u[i]+t.u[i+1]
                    normal = np.array([-direction[1],direction[0]]) / np.linalg.norm(direction)
                    for side in (-.67, 0., .67):
                        x,y = pt + normal*side
                        for roof in roofs[i:i+2]:
                            self.assertTrue(roof.blocks_ray((x,y,4.8),(x,y,0.)))
                inside = t.membership(route.xy)
                self.assertEqual(np.count_nonzero(inside & ~np.roll(inside, 1)), int(mode=='through'))
                if mode=='through':
                    dyaw = np.diff(route.yaw[inside])
                    self.assertGreater(abs(dyaw.sum()), ARC_ANGLE_RAD[0]-.06)
                    self.assertTrue(np.all(dyaw*dyaw.sum() > 0))
                    bends.add((t.width, np.sign(dyaw.sum())))
        self.assertEqual(len(bends), 6)
        self.assertEqual(counts, {1, 2})
