"""Single-route native backend for Stage B qualification, not a training entry point."""
from dataclasses import dataclass
import math
import numpy as np

from projectairsim.types import Pose as SDKPose
from environments.b_env import Frame
from environments.stage_b_score import Geometry, PLAN_STEPS
from geometry.local_broadphase import LocalGeometry
from simulation.frame_fence import FrameFence
from simulation.math3d import DT, Pose
from simulation.preflight import pixels


@dataclass(frozen=True)
class BTrack:
    north: float
    east: float
    up: float
    yaw: float
    yaw_rate: float
    speed: float
    vertical_period: float
    amplitude: float
    direction: int

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Route contains a non-finite parameter")
        if not (.60 <= self.speed <= .95 and .9 <= self.amplitude <= 1.1 and
                10 <= self.vertical_period <= 14 and self.direction in (-1,1)
                and .01 < abs(self.yaw_rate) < .3):
            raise ValueError("Route outside the qualified B prototype range")

    @classmethod
    def from_draft(cls,row):
        if row["region"]!="train" or row["duration_s"]!=12.0:
            raise ValueError("This diagnostic must not open a validation/test route")
        return cls(*row["target_initial_neu_m"],row["start_yaw_rad"],
                   row["target_horizontal_yaw_rate_rad_s"],row["speed_m_s"],
                   row["vertical_period_s"],row["vertical_amplitude_m"],
                   row["initial_vertical_direction"])

    def target(self,tick):
        if not 0<=tick<=PLAN_STEPS:
            raise ValueError("Out-of-range route tick")
        t=tick*DT
        yaw=self.yaw+self.yaw_rate*t
        n=self.north+self.speed/self.yaw_rate*(math.sin(yaw)-math.sin(self.yaw))
        e=self.east-self.speed/self.yaw_rate*(math.cos(yaw)-math.cos(self.yaw))
        z=self.up+self.direction*self.amplitude*math.sin(2*math.pi*t/self.vertical_period)
        return Pose(n,e,z,yaw)

    def ref_follower(self,tick):
        q=self.target(tick)
        return Pose(q.north-2*math.cos(q.yaw),q.east-2*math.sin(q.yaw),q.up,q.yaw)

    def reference_command(self,tick):
        z0=self.target(tick).up
        z1=self.target(tick+1).up
        return (self.speed/.75-1.,-2.*self.yaw_rate,self.yaw_rate/1.5,(z1-z0)/(DT*.8))


def _checked_pose(robot,wanted):
    current=Pose.from_sdk(SDKPose(robot.get_ground_truth_pose()))
    gap=math.dist((current.north,current.east,current.up),(wanted.north,wanted.east,wanted.up))
    yaw_err=abs(math.remainder(current.yaw-wanted.yaw,2*math.pi))
    if gap>.003 or yaw_err>.003:
        raise RuntimeError(f"Unmatched simulated pose: {gap:.6f} m, {yaw_err:.6f} rad")
    return current


def _pair_near(previous, current, target_previous, target_current):
    def p(a):
        return np.array((a.north,a.east,a.up),dtype=np.float64)
    s=p(previous)-p(target_previous)
    e=p(current)-p(target_current)
    # Conservative continuous box around the two combined body envelopes.
    pad=np.array((.813,.813,.30))
    lower,upper=0.,1.
    for i,d in enumerate(e-s):
        if abs(d)<1e-12:
            if abs(s[i])>pad[i]:
                return False
            continue
        a,b=sorted(((-pad[i]-s[i])/d,(pad[i]-s[i])/d))
        lower=max(lower,a);upper=min(upper,b)
    return bool(lower<=upper)


class SingleBBackend:
    """
    Each input commands the follower only. Target motion and same-time
    truth are internal to the backend. The sole public observation is RGB.
    """
    def __init__(self,world,pursuer,target,target_visual,frames,tracks,geometry,region_bounds):
        self.world=world
        self.pursuer=pursuer
        self.target=target
        self.visual=target_visual
        self.frames=frames
        self.tracks=dict(tracks)
        self.geometry:LocalGeometry=geometry
        self.bounds=tuple(region_bounds)
        self.fence=FrameFence(timeout_s=8)
        self.step_number=None
        if len(self.bounds)!=4 or self.bounds[0]>=self.bounds[1] or self.bounds[2]>=self.bounds[3]:
            raise ValueError("Invalid surveyed horizontal limits")

    def reset(self,*,seed,route_id):
        if route_id is None:
            route_id=sorted(self.tracks)[int(seed)%len(self.tracks)]
        if route_id not in self.tracks:
            raise ValueError("Unknown or unqualified route")
        self.track=self.tracks[route_id]
        self.p=self.track.ref_follower(0)
        self.q=self.track.target(0)
        self.step_number=0
        self._set_poses(self.p,self.q)
        # No old/new mixing after teleport: fence two unscored 50 ms epochs.
        self.fence.advance(self.world,self.frames)
        z=self.fence.advance(self.world,self.frames)
        return self._packet(z,self.p,self.q,self.p,self.q)

    def _set_poses(self,p,q):
        if not self.pursuer.set_pose(SDKPose(p.sdk()),reset_kinematics=True):
            raise RuntimeError("Rejected follower pose")
        if not self.target.set_pose(SDKPose(q.sdk()),reset_kinematics=True):
            raise RuntimeError("Rejected target pose")
        if not self.world.set_object_pose(self.visual,SDKPose(q.sdk()),True):
            raise RuntimeError("Rejected target render mesh pose")

    def _packet(self,z,p,q,p_old,q_old):
        ps=_checked_pose(self.pursuer,p)
        qs=_checked_pose(self.target,q)
        vis=Pose.from_sdk(SDKPose(self.world.get_object_pose(self.visual)))
        if math.dist((vis.north,vis.east,vis.up),(qs.north,qs.east,qs.up))>.003:
            raise RuntimeError("Unmatched target RGB presentation pose")
        x0,x1,y0,y1=self.bounds
        horizontal=not (x0<=ps.north<=x1 and y0<=ps.east<=y1)
        ground=self.track.up-3.0
        high=ps.up-ground>4.70
        low=ps.up-ground<1.30
        hit=self.geometry.swept_body_broadphase(p_old,ps) or _pair_near(p_old,ps,q_old,qs)
        ray=False if hit or horizontal or high or low else not self.geometry.blocked_center_ray_broadphase(ps,qs)
        g=Geometry(ray,collision=hit,horizontal_out=horizontal,too_high=high,too_low=low)
        state=int(self.world.get_sim_time())
        return Frame(pixels(z),state,int(z["time_stamp"]),ps,qs,g,self.step_number==PLAN_STEPS)

    def advance(self,command):
        if self.step_number is None or self.step_number>=PLAN_STEPS:
            raise RuntimeError("Reset required before advancing")
        before_p,before_q=self.p,self.q
        self.step_number+=1
        self.p=self.p.advance(command)
        self.q=self.track.target(self.step_number)
        self._set_poses(self.p,self.q)
        z=self.fence.advance(self.world,self.frames)
        return self._packet(z,self.p,self.q,before_p,before_q)

    def close(self):
        self.step_number=None
