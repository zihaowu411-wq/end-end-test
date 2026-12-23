"""Regression checks for the mixed three-action RGB curriculum."""
import unittest
import math

import numpy as np

from corridors import (ARENAS, SECONDS, STAGE_3C_RGB, REAR_MIN_GAP_M,
                       altitude_for, opening_for, new_route, car_block_gap, footprint_gap)
from ground_tracking_env import GroundVehicleTracking, Pose, rear_start, optical_lead_m
from mixed_course import KINDS, LENGTH_OPTIONS, SPACING_M
from scene import DT, CAR_CHASSIS_Z_M


class MixedCourseTest(unittest.TestCase):
    def route(self,seed):
        return new_route(STAGE_3C_RGB, np.random.default_rng(seed))

    def test_deterministic_and_archived(self):
        self.assertEqual(ARENAS[STAGE_3C_RGB], (40.,40.))
        self.assertEqual(SECONDS[STAGE_3C_RGB],100)
        self.assertEqual(SECONDS['3C'],120)
        self.assertEqual(opening_for(STAGE_3C_RGB),1.)
        self.assertEqual(altitude_for(STAGE_3C_RGB),4.8)
        a,b=self.route(317),self.route(317)
        np.testing.assert_array_equal(a.xy,b.xy)
        self.assertEqual(a.solids,b.solids)
        self.assertEqual(a.tunnel_modes,b.tunnel_modes)
        self.assertEqual([x.kind for x in a.tunnels],list(KINDS))

    def test_course_clearance_and_slots(self):
        counts,turns,sides=set(),set(),set()
        signature=None
        for seed in [*range(45),61,152,317]:
            r=self.route(seed)
            self.assertEqual((len(r.solids),len(r.tunnels),len(r.xy)),(14,5,2001))
            self.assertEqual(len(r.detours),2)
            self.assertEqual(len(r.loops),2)
            for a,b,theta in r.loops:
                self.assertLess(np.linalg.norm(r.xy[a]-r.xy[b]),.045)
                self.assertAlmostEqual(r.yaw[b]-r.yaw[a],theta,delta=.005)
                self.assertTrue(275<=abs(math.degrees(theta))<=310)
                self.assertTrue(all(not p.membership(r.xy[a:b+1]).any() for p in r.tunnels))
            self.assertGreaterEqual(r.minimum_clearance,REAR_MIN_GAP_M)
            self.assertTrue(np.all(np.abs(r.xy)<16.5))
            self.assertLess(max(abs(r.yaw_rate)),1.55)
            self.assertTrue(np.all((r.forward_speed>=.70)&(r.forward_speed<=.84)))
            actual=np.linalg.norm(np.diff(r.xy,axis=0),axis=1)/DT
            np.testing.assert_allclose(actual,r.forward_speed,atol=2e-4)
            for frame,k in r.detours:
                block=r.solids[k]
                dx,dy=block.local(*r.xy[frame])
                self.assertLess(dx,-2.)
                self.assertLess(abs(dy),.01)
                # Continuing straight would take the bumper into the solid.
                ahead=r.xy[frame]-dx*np.array([math.cos(r.yaw[frame]),math.sin(r.yaw[frame])])
                self.assertLess(car_block_gap(block,*ahead,r.yaw[frame]),0)
                self.assertGreaterEqual(np.min(car_block_gap(block,*r.xy.T,r.yaw)),.18)
            env=object.__new__(GroundVehicleTracking)
            env.task_stage=STAGE_3C_RGB
            env.spawn_z=altitude_for(STAGE_3C_RGB)
            env.set_obstacles(r)
            sig=[(b.width,b.length,b.height,b.base_z) for b in env.obstacles]
            if signature is None:signature=sig
            self.assertEqual(sig,signature)
            self.assertEqual(len(sig),296)
            occupied=[]
            for group in [[b.bounds()] for b in r.solids]+[[b.bounds() for b in t.components()[2::3]] for t in r.tunnels]:
                self.assertTrue(all(footprint_gap(b,q)>=SPACING_M for b in group for q in occupied))
                occupied.extend(group)
            from mixed_course import TUNNEL_GAP_M
            roofs_so_far=[]
            for tunnel in r.tunnels:
                tiles=[b.bounds() for b in tunnel.components()[2::3]]
                self.assertTrue(all(footprint_gap(b,c)>=TUNNEL_GAP_M for b in tiles for c in roofs_so_far))
                roofs_so_far.extend(tiles)
            trips=[]
            for k,(t,mode) in enumerate(zip(r.tunnels,r.tunnel_modes)):
                self.assertIn(t.width,LENGTH_OPTIONS[k])
                if k==2:
                    self.assertTrue(6<=t.width<=8 if abs(t.turns[0])==math.pi/2 else 4<=t.width<=6)
                if k in (3,4):
                    self.assertTrue(70<=abs(np.degrees(t.turns[0]))<=90)
                    self.assertEqual(t.turns[0],-t.turns[1])
                self.assertTrue(all(b.length==1. for b in t.centers))
                roofs=t.components()[2::3]
                # Test roof continuity at the outer edge on both sides of every joint.
                for j,pt in enumerate(t.line[1:-1]):
                    direction=t.u[j]+t.u[j+1]
                    normal=np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
                    for side in (-.67,0.,.67):
                        x,y=pt+normal*side
                        self.assertTrue(all(b.blocks_ray((x,y,4.8),(x,y,0.)) for b in roofs[j:j+2]))
                ix=np.flatnonzero(t.membership(r.xy))
                self.assertEqual(bool(len(ix)),mode=='through')
                if not len(ix): continue
                self.assertEqual(len(ix),ix[-1]-ix[0]+1)
                trips.append((ix[0],ix[-1]))
                a=r.yaw[ix]
                self.assertAlmostEqual(a[-1]-a[0],sum(t.turns),delta=.055)
                if k==2 and abs(t.turns[0])==math.pi/2:
                    turns.add(np.sign(t.turns[0]))
                if k in (3,4):
                    self.assertAlmostEqual(np.ptp(a),abs(t.turns[0]),delta=.05)
                    sides.add(np.sign(t.turns[0]))
            counts.add(len(trips))
            trips.sort()
            for a,b in zip(trips,trips[1:]):
                self.assertGreaterEqual((b[0]-a[1]-1)*DT,6.)
                self.assertGreaterEqual(np.linalg.norm(np.diff(r.xy[a[1]+1:b[0]+1],axis=0),axis=1).sum(),5.)
        self.assertEqual(counts,{2,3,4})
        self.assertEqual(turns,{-1,1})
        self.assertEqual(sides,{-1,1})

    def test_corner_schedule(self):
        from mixed_course import scheduled_radius, _piece, new_mixed_route, CORNER_LENGTHS_M
        self.assertEqual([scheduled_radius(k) for k in (0,1999,2000,3999,4000,7500)],
                         [3.,3.,2.25,2.25,1.5,1.5])
        with self.assertRaises(ValueError):
            new_mixed_route(np.random.default_rng(0),corner_radius=4.)
        for radius in [3.,2.25,1.5]:
            for side in (-1,1):
                for length in CORNER_LENGTHS_M:
                    xy,a=_piece(np.zeros(2),0.,length,(side*math.pi/2,),corner_radius=radius)
                    leg=(length-radius*math.pi/2)/2.
                    mask=(abs(a)>0)&(abs(a)<math.pi/2)
                    np.testing.assert_allclose(np.linalg.norm(xy[mask]-[leg,side*radius],axis=1),radius)
                    self.assertAlmostEqual(a[-1],side*math.pi/2)
            for seed in [17,24]:
                route=new_mixed_route(np.random.default_rng(seed),corner_radius=radius)
                self.assertGreaterEqual(route.minimum_clearance,REAR_MIN_GAP_M)
                self.assertEqual(len(route.xy),2001)
        expected=self.route(48004)
        actual=new_mixed_route(np.random.default_rng(48004),corner_radius=1.5)
        np.testing.assert_array_equal(expected.xy,actual.xy)

    def test_joint_course(self):
        from mixed_course import JOINT_S_TURNS,new_mixed_route
        for radius,(lo,hi) in JOINT_S_TURNS.items():
            for seed in (17,18,24,47):
                route=new_mixed_route(np.random.default_rng(seed),corner_radius=radius,joint=True)
                self.assertEqual(len(route.solids),14)
                self.assertEqual(route.tunnels[0].kind,"line")
                self.assertEqual(len(route.detours),2)
                self.assertGreaterEqual(route.minimum_clearance,REAR_MIN_GAP_M)
                self.assertEqual(abs(route.tunnels[2].turns[0]),math.pi/2)
                self.assertTrue(route.tunnels[2].membership(route.xy).any())
                self.assertTrue(any(t.membership(route.xy).any() for t in route.tunnels[3:]))
                for t in route.tunnels[3:]:
                    self.assertTrue(lo<=abs(math.degrees(t.turns[0]))<=hi)
                    self.assertAlmostEqual(sum(t.turns),0.)
        with self.assertRaises(ValueError):
            new_mixed_route(np.random.default_rng(0),corner_radius=2.,joint=True)

    def test_unchanged_occluded_reward(self):
        r=self.route(317)
        env=object.__new__(GroundVehicleTracking)
        lead=optical_lead_m(4.8)
        env.__dict__.update(task_stage=STAGE_3C_RGB,route=r,spawn_z=4.8,
                            arena_size=(40.,40.),rear_follow=True,nominal_lead_m=lead,
                            duration=2000,image_stamp=0,sim_stamp=0,previous_velocity=None)
        env.set_obstacles(r)
        for k,t in enumerate(r.tunnels):
            idx=np.flatnonzero(t.membership(r.xy))
            if not len(idx):continue
            i=idx[len(idx)//2]
            env.elapsed=i
            env.portal_ids={i:k}
            car=Pose(*r.xy[i],r.yaw[i],CAR_CHASSIS_Z_M)
            start=rear_start(car,lead,4.8,0.,0.)
            d=env.measure_ground(start,car,False)
            value=env.course_reward(d,[0.,0.],env.base_reward(d))
            self.assertFalse(d['clear_los'] or d['geometric_reward_active'] or d['tracked_los'])
            self.assertTrue(d['reward_valid'])
            self.assertAlmostEqual(value,1.)

    def test_quarter_circle_and_s_bends(self):
        from mixed_course import (CORNER_RADIUS_M, CORNER_LENGTHS_M, S_TURN_DEG,
                                  _piece, _tunnel, config)
        self.assertEqual(CORNER_RADIUS_M,1.5)
        self.assertEqual(S_TURN_DEG,(70.,90.))
        self.assertEqual(CORNER_LENGTHS_M,(6.,6.5,7.,7.5,8.))
        self.assertEqual(config()['right_angle_radius_m'],1.5)
        for side in (-1,1):
            for k,lengths,angles in [(2,CORNER_LENGTHS_M,[90.]),(3,LENGTH_OPTIONS[3],[70.,80.,90.])]:
                for length in lengths:
                    for angle in angles:
                        theta=side*math.radians(angle)
                        turns=(theta,) if k==2 else (theta,-theta)
                        xy,h=_piece(np.zeros(2),0.,length,turns)
                        if k==2:
                            leg=(length-math.pi*1.5/2)/2
                            np.testing.assert_allclose(xy[-1],[leg+1.5,side*(leg+1.5)],atol=1e-9)
                            middle=(abs(h)>0)&(abs(h)<math.pi/2)
                            np.testing.assert_allclose(np.linalg.norm(xy[middle]-[leg,side*1.5],axis=1),1.5)
                            self.assertAlmostEqual(h[-1],theta)
                        else:
                            self.assertAlmostEqual(h[len(h)//2],theta)
                            self.assertAlmostEqual(h[-1],0.)
                        portal=_tunnel(xy,k,[length]*5,[turns]*5)
                        for block in portal.components():
                            if block.base_z==0:
                                self.assertGreaterEqual(car_block_gap(block,*xy.T,h).min(),REAR_MIN_GAP_M)
                        roof=portal.components()[2::3]
                        for j,pt in enumerate(portal.line[1:-1]):
                            v=portal.u[j]+portal.u[j+1]
                            sidevec=np.array([-v[1],v[0]])/np.linalg.norm(v)
                            for sign in (-1,1):
                                x,y=pt+sign*(.68-1.e-9)*sidevec
                                self.assertTrue(all(b.blocks_ray((x,y,4.8),(x,y,0.)) for b in roof[j:j+2]))
