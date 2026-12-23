"""Regression tests for free-view ground tracking, independent of training."""
import math
import unittest
import numpy as np

from corridors import (REAR_STAGE, OPEN_REAR_STAGE, new_route, altitude_for, opening_for,
                       CAR_OUTER_WIDTH_M, REAR_MIN_GAP_M, car_block_gap)
from course_sight import sight
from ground_tracking_env import (
    GroundVehicleTracking, Pose, MAX_YAW_RATE, CAMERA_PITCH_RAD, CAMERA_Z_OFFSET_M,
    CAR_ROOF_Z_M, CAR_CHASSIS_Z_M, ROOF_BACK_M, rear_motion, rear_start, shifted,
    TRACK_RADIUS_M, ground_tracking_reward,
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
                                 task_stage=REAR_STAGE,guidance_portal=-1,rear_follow=True,obstacles=(),ground_obstacles=(),tunnels=(),
                                 maximum_obstacle_height=0.,elapsed=0,image_stamp=0,sim_stamp=0)

    def test_free_view_after_aligned_start(self):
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
                lateral=self.env.measure_ground(side,car,False)
                self.assertAlmostEqual(lateral['view_error_m'],0.)
                self.assertAlmostEqual(lateral['image_center_score'],1.)
                self.assertGreater(lateral['rear_error_m'],TRACK_RADIUS_M)
                self.assertEqual(sight(lateral,()),(True,True,True))
                self.assertTrue(lateral['valid'])
                self.assertAlmostEqual(lateral['tracking_error_m'],
                                       abs(lateral['distance']-self.lead-ROOF_BACK_M))
                turned=self.env.measure_ground(Pose(goal.x,goal.y,yaw,self.h),car,False)
                self.assertAlmostEqual(turned['rear_error_m'],0.)
                self.assertFalse(turned['valid'])
                self.assertFalse(sight(turned,())[2])

    def test_range_visibility_and_reward(self):
        car=Pose(0.,0.,0.,CAR_CHASSIS_Z_M)
        def measure(diff=0., yaw=0., failed=False):
            return self.env.measure_ground(
                Pose(-self.lead-ROOF_BACK_M-diff,0.,yaw,self.h),car,failed)
        def score(d):
            return ground_tracking_reward(d['tracking_error_m'], d['visible'],
                                          d['failed'],center_score=d['image_center_score'])
        self.assertAlmostEqual(score(measure()),1.)
        for sign in (-1,1):
            inside=measure(sign*.699)
            outside=measure(sign*.701)
            self.assertTrue(inside['valid'])
            self.assertFalse(outside['valid'])
            self.assertTrue(outside['visible'])
            self.assertGreater(score(inside)-score(outside),.349)
        off=measure(yaw=.4)
        self.assertTrue(off['valid'])
        self.assertAlmostEqual(off['tracking_error_m'],0.)
        self.assertLess(score(off),score(measure()))
        self.assertAlmostEqual(score(off),score(measure(yaw=-.4)))
        lost=measure(yaw=math.pi)
        self.assertEqual(sight(lost,()),(True,False,False))
        self.assertAlmostEqual(score(lost),-.15)
        self.assertEqual(score(measure(failed=True)),-5.)
        self.assertAlmostEqual(ground_tracking_reward(.85,True,center_score=.5),.325)
        self.assertAlmostEqual(ground_tracking_reward(.85,True),.325)
        self.assertAlmostEqual(ground_tracking_reward(0.,False),.50)

    def test_stage1_diagnostics_do_not_change_score(self):
        self.env.task_stage=OPEN_REAR_STAGE
        self.env.portal_ids=[-1]
        self.env.previous_velocity=None
        car=Pose(0.,0.,0.,CAR_CHASSIS_Z_M)
        d=self.env.measure_ground(rear_start(car,self.lead,self.h,0.,0.),car,False)
        base=ground_tracking_reward(d['tracking_error_m'], d['visible'],center_score=d['image_center_score'])
        d.update(rear_error_m=8.,view_error_m=7.,yaw_error_rad=math.pi,behind_m=-3.)
        self.assertEqual(self.env.course_reward(d,[0.,0.],base),1.)
        self.assertTrue(d['tracked_los'])
        self.assertAlmostEqual(self.env.course_reward(d,[.3,0.],base),.90)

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
        for offset in (math.pi/2,-math.pi/2,math.pi):
            self.assertLess(score(angle+offset),score(angle))
        self.env.previous_velocity=None
        # A displaced view-axis projection must still cost reward in a tunnel.
        off=Pose(*shifted(*roof,angle,-self.lead-.45),angle,self.h)
        info=self.env.measure_ground(off,car,False)
        score_off=self.env.course_reward(info,[0.,0.],0.)
        self.assertTrue(info['geometric_reward_active'])
        self.assertLess(score_off,.65)


    def test_soft_rear_does_not_gate_validity(self):
        self.env.previous_velocity=None
        self.env.portal_ids=[-1]
        car=Pose(0.,0.,0.,CAR_CHASSIS_Z_M)
        def get(yaw):
            roof=shifted(car.x,car.y,car.yaw,-ROOF_BACK_M)
            pos=Pose(*shifted(*roof,yaw,-self.lead),yaw,self.h)
            d=self.env.measure_ground(pos,car,False)
            value=self.env.course_reward(d,[0.,0.],0.)
            self.assertTrue(d['tracked_los'])
            self.assertEqual(d['reward_mode'],'visible')
            return value
        self.assertAlmostEqual(get(0.),1.)
        self.assertGreater(get(math.pi/2),.8)
        self.assertLess(get(math.pi/2),get(0.))
        self.assertAlmostEqual(get(math.pi/2),get(-math.pi/2))

    def test_exit_until_clear_then_recovery(self):
        route=self.env.route
        self.env.set_obstacles(route)
        k=route.tunnel_modes.index('through')
        tunnel=route.tunnels[k]
        a=math.atan2(tunnel.u[0,1],tunnel.u[0,0])
        self.env.previous_velocity=None
        def sample(off,lag=0.,yaw=0.,crash=False):
            car=Pose(*shifted(*tunnel.line[-1],a,off),a,CAR_CHASSIS_Z_M)
            pos=Pose(*shifted(car.x,car.y,a,-self.lead-ROOF_BACK_M-lag),a+yaw,self.h)
            d=self.env.measure_ground(pos,car,crash)
            self.env.portal_ids=[k if d['target_in_tunnel'] else -1]
            return self.env.course_reward(d,[0.,0.],0.),d
        self.assertEqual(sample(-.25)[1]['reward_mode'],'tunnel')
        score,d=sample(.1)
        self.assertFalse(d['clear_los'])
        self.assertFalse(d['target_in_tunnel'])
        self.assertEqual(d['portal_id'],-1)
        self.assertEqual(d['guidance_portal_id'],k)
        self.assertEqual(d['reward_mode'],'exit_occlusion')
        self.assertLess(sample(.1,lag=.8)[0],score)
        self.assertLess(sample(.1,yaw=math.pi)[0],score)
        self.assertEqual(sample(.1,crash=True)[0],-5.)
        self.assertEqual(sample(1.4)[1]['reward_mode'],'visible')
        self.assertEqual(self.env.guidance_portal,-1)
        r,d=sample(1.4,yaw=1.7)
        self.assertEqual(d['reward_mode'],'recovery')
        self.assertFalse(d['valid'])
        self.assertGreater(r,sample(1.4,yaw=math.pi)[0])

if __name__=='__main__':
    unittest.main()
