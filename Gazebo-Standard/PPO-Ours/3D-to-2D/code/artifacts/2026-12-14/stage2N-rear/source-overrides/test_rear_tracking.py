"""Regression tests for heading-relative ground tracking, independent of training."""
import math
import unittest
import numpy as np

from corridors import (REAR_STAGE, OPEN_REAR_STAGE, new_route, altitude_for, opening_for,
                       CAR_OUTER_WIDTH_M, REAR_MIN_GAP_M, car_block_gap)
from course_sight import sight
from ground_tracking_env import (
    GroundVehicleTracking, Pose, MAX_YAW_RATE, CAMERA_PITCH_RAD, CAMERA_Z_OFFSET_M,
    CAR_ROOF_Z_M, CAR_CHASSIS_Z_M, ROOF_BACK_M, rear_motion, rear_start, shifted,
)
from scene import DT


class RearTrackingTest(unittest.TestCase):
    def setUp(self):
        self.h = altitude_for(REAR_STAGE)
        self.lead = (self.h+CAMERA_Z_OFFSET_M-CAR_ROOF_Z_M)/math.tan(CAMERA_PITCH_RAD)
        # Only the geometric functions are exercised, with no Gazebo services.
        self.env = object.__new__(GroundVehicleTracking)
        self.env.__dict__.update(route=new_route(REAR_STAGE,np.random.default_rng(40095)),duration=500,
                                 arena_size=(30.,30.),spawn_z=self.h,nominal_lead_m=self.lead,
                                 rear_follow=True,obstacles=(),ground_obstacles=(),tunnels=(),
                                 maximum_obstacle_height=0.,elapsed=0,image_stamp=0,sim_stamp=0)

    def test_rotation_and_invalid_side_view(self):
        for a in np.linspace(-math.pi, math.pi, 17):
            car=Pose(.1, -.2, a, CAR_CHASSIS_Z_M)
            goal=rear_start(car,self.lead,self.h,0.,0.)
            data=self.env.measure_ground(goal,car,False)
            self.assertTrue(data['valid'])
            self.assertEqual(sight(data,()),(True,True,True))
            self.assertAlmostEqual(data['camera_u'],0.)
            self.assertAlmostEqual(data['camera_v'],0.)
            self.assertAlmostEqual(data['tracking_error_m'],0.)
            for delta in (math.pi/2, -math.pi/2, math.pi):
                yaw=a+delta
                roof=shifted(car.x, car.y, a, -ROOF_BACK_M)
                side=Pose(*shifted(*roof, yaw, -self.lead), yaw, self.h)
                wrong=self.env.measure_ground(side,car,False)
                self.assertAlmostEqual(wrong['view_error_m'],0.)
                self.assertEqual(sight(wrong,()),(True,True,False))
                self.assertFalse(wrong['valid'])
                turned=self.env.measure_ground(Pose(goal.x,goal.y,yaw,self.h),car,False)
                self.assertAlmostEqual(turned['rear_error_m'],0.)
                self.assertFalse(turned['valid'])
                self.assertFalse(sight(turned,())[2])

    def test_free_rear_routes(self):
        self.assertIsNone(opening_for(OPEN_REAR_STAGE))
        self.assertEqual(altitude_for(OPEN_REAR_STAGE),self.h)
        sectors=set()
        for seed in range(40000,40100):
            r=new_route(OPEN_REAR_STAGE,np.random.default_rng(seed))
            self.assertFalse(r.tunnels or r.solids or r.tunnel_modes)
            self.assertEqual(len(r.xy),501)
            self.assertTrue(r.yaw_rate.min()<0<r.yaw_rate.max())
            self.assertGreaterEqual(r.forward_speed.min(),.69599)
            self.assertLessEqual(r.forward_speed.max(),.90001)
            self.assertLessEqual(abs(r.xy).max(),10.75)
            self.assertLess(np.hypot(r.forward_speed,(self.lead+ROOF_BACK_M)*r.yaw_rate).max(),1.60)
            sectors.add(int(np.degrees(r.yaw[0])%360//45))
        self.assertEqual(len(sectors),8)

    def test_kinematics(self):
        pose=Pose(0.,0.,math.pi/2,self.h)
        moved,v,cmd=rear_motion(pose,[1.,0.,0.])
        np.testing.assert_allclose(v,[0.,1.6],atol=1e-6)
        self.assertAlmostEqual(moved.z,self.h)
        moved,v,_=rear_motion(pose,[0.,1.,0.])
        np.testing.assert_allclose(v,[-1.6,0.],atol=1e-6)
        moved,v,cmd=rear_motion(Pose(0.,0.,math.pi-.005,self.h),[0.,0.,1.])
        self.assertAlmostEqual(moved.yaw, -math.pi-.005+DT*MAX_YAW_RATE)
        np.testing.assert_allclose(v,0.)
        moved,v,_=rear_motion(pose,[1.,-1.,1.])
        self.assertLessEqual(np.linalg.norm(v),1.600001)
        with self.assertRaises(ValueError):
            rear_motion(pose,[0.,0.])

    def test_same_scenery(self):
        for seed in range(40000,40016):
            a,b=(new_route(k,np.random.default_rng(seed)) for k in ('2N',REAR_STAGE))
            self.assertEqual(len(b.xy),501)
            np.testing.assert_allclose(a.xy[::6],b.xy[::5],atol=1e-8)
            self.assertAlmostEqual(b.forward_speed.mean(),1.2*a.forward_speed.mean())
            np.testing.assert_allclose(np.diff(b.yaw)/DT,b.yaw_rate)
            self.assertLessEqual(np.max(abs(b.yaw_rate)),1.55)
            self.assertEqual(a.tunnel_modes,b.tunnel_modes)
            self.assertEqual(a.solids,b.solids)
            self.assertGreaterEqual(b.minimum_clearance, REAR_MIN_GAP_M)
            for t,u in zip(a.tunnels,b.tunnels):
                np.testing.assert_array_equal(t.line,u.line)
                np.testing.assert_array_equal(t.membership(a.xy[::6]),u.membership(b.xy[::5]))
                self.assertAlmostEqual(t.centers[0].length, 2.)
                self.assertAlmostEqual(u.centers[0].length, 1.)
                self.assertAlmostEqual(u.pieces[-1].length, 1.36)

    def test_tight_opening(self):
        self.assertEqual(opening_for(REAR_STAGE),1.)
        self.assertEqual(opening_for('2N'),2.)
        for portal in self.env.route.tunnels:
            x, y = portal.line.mean(axis=0)
            a = portal.pieces[-1].yaw
            for sign,post in zip((-1,1),portal.pieces[:2]):
                gap=car_block_gap(post,x,y,a)
                self.assertAlmostEqual(gap,(1.-CAR_OUTER_WIDTH_M)/2)
                self.assertLess(car_block_gap(post,x,y,a+math.pi/2),0.)
                left=np.array([-math.sin(a),math.cos(a)])
                pos=np.array([x,y])+sign*.06*left
                self.assertLess(car_block_gap(post,*pos,a),0.)
                samples=car_block_gap(post,*np.array([[x,y],pos]).T,np.array([a,a]))
                self.assertAlmostEqual(gap,samples[0])
                self.assertLess(samples[1],0.)

    def test_tunnel_reward(self):
        route=new_route(REAR_STAGE,np.random.default_rng(40095))
        self.env.set_obstacles(route)
        k=route.tunnel_modes.index('through')
        tunnel=route.tunnels[k]
        self.env.portal_ids=[k]
        angle=math.atan2(tunnel.u[0,1],tunnel.u[0,0])
        car=Pose(tunnel.x,tunnel.y,angle,CAR_CHASSIS_Z_M)
        roof=shifted(car.x,car.y,angle,-ROOF_BACK_M)
        def score(yaw):
            self.env.previous_velocity=None
            pos=Pose(*shifted(*roof,yaw,-self.lead),yaw,self.h)
            d=self.env.measure_ground(pos,car,False)
            val=self.env.course_reward(d,[0.,0.],0.)
            self.assertTrue(d['geometric_reward_active'])
            self.assertFalse(d['clear_los'])
            return val
        self.assertAlmostEqual(score(angle),.65)
        self.assertLess(score(angle+math.pi/2),score(angle))


if __name__=='__main__':
    unittest.main()
