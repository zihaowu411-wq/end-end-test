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
        self.assertEqual(SECONDS[STAGE_3C_RGB],60)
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
            self.assertEqual((len(r.solids),len(r.tunnels),len(r.xy)),(14,5,1201))
            self.assertEqual(len(r.detours),2)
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
            self.assertEqual(len(sig),149)
            occupied=[]
            for group in [[b.bounds()] for b in r.solids]+[[b.bounds() for b in t.components()[2::3]] for t in r.tunnels]:
                self.assertTrue(all(footprint_gap(b,q)>=SPACING_M for b in group for q in occupied))
                occupied.extend(group)
            trips=[]
            for k,(t,mode) in enumerate(zip(r.tunnels,r.tunnel_modes)):
                self.assertIn(t.width,LENGTH_OPTIONS[k])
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
            gap=min((b[0]-a[1])*DT for a,b in zip(trips,trips[1:]))
            self.assertGreaterEqual(gap,2.)
            self.assertLess(gap,4.25)
        self.assertEqual(counts,{2,3,4})
        self.assertEqual(turns,{-1,1})
        self.assertEqual(sides,{-1,1})

    def test_unchanged_occluded_reward(self):
        r=self.route(317)
        env=object.__new__(GroundVehicleTracking)
        lead=optical_lead_m(4.8)
        env.__dict__.update(task_stage=STAGE_3C_RGB,route=r,spawn_z=4.8,
                            arena_size=(40.,40.),rear_follow=True,nominal_lead_m=lead,
                            duration=1200,image_stamp=0,sim_stamp=0,previous_velocity=None)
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

