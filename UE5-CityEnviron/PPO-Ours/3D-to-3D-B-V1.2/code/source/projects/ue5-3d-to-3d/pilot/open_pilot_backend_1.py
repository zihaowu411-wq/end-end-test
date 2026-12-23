"""Camera projection and native transport used by the preflight only."""
import math
from projectairsim.types import Pose as SDKPose
from environments.live_b_backend import SingleBBackend,_checked_pose,_pair_near
from environments.stage_b_score import Geometry,PLAN_STEPS,project
from environments.b_env import Frame
from simulation.math3d import Pose
from simulation.preflight import pixels

class OpenPilotBackend(SingleBBackend):
    def _packet(self,z,p,q,p_old,q_old):
        ps=_checked_pose(self.pursuer,p);qs=_checked_pose(self.target,q)
        vis=Pose.from_sdk(SDKPose(self.world.get_object_pose(self.visual)))
        if math.dist((vis.north,vis.east,vis.up),(qs.north,qs.east,qs.up))>.003:
            raise RuntimeError('Render presentation pose mismatch')
        x0,x1,y0,y1=self.bounds
        horizontal=not(x0<=ps.north<=x1 and y0<=ps.east<=y1)
        ground=self.track.terrain_datum_m
        high=ps.up-ground>4.70;low=ps.up-ground<1.30
        hit=self.geometry.swept_body_broadphase(p_old,ps) or _pair_near(p_old,ps,q_old,qs)
        proj=project(ps,qs)
        # An off-image target cannot contribute visible tracking reward.
        # Do not invent a clear ray outside the surveyed area.
        ray=bool(proj.inside_fov and not (hit or horizontal or high or low)
                 and not self.geometry.blocked_center_ray_broadphase(ps,qs))
        g=Geometry(ray,collision=hit,horizontal_out=horizontal,too_high=high,too_low=low)
        now=int(self.world.get_sim_time())
        return Frame(pixels(z),now,int(z['time_stamp']),ps,qs,g,self.step_number==PLAN_STEPS)
