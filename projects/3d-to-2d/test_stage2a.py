"""Stage 2A: separate projected reward from measurable, visible tracking."""
import math
import unittest
import numpy as np
from corridors import (STAGE_2A, REAR_STAGE, REAR_MIN_GAP_M, SECONDS, new_route,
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

    def test_projection_reward_and_independent_los(self):
        env = object.__new__(GroundVehicleTracking)
        r = new_route(STAGE_2A, np.random.default_rng(40095))
        h = altitude_for(STAGE_2A)
        lead = optical_lead_m(h)
        k = r.tunnel_modes.index('through')
        t = r.tunnels[k]
        a = math.atan2(t.u[0,1], t.u[0,0])
        car = Pose(t.x,t.y,a,CAR_CHASSIS_Z_M)
        start = rear_start(car,lead,h,0.,0.)
        env.__dict__.update(route=r,duration=500,arena_size=(30.,30.),spawn_z=h,
                            nominal_lead_m=lead,task_stage=STAGE_2A,rear_follow=True,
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

