"""Native V6 geometry and RGB, V5 HV reward. Geometry never goes into obs."""
import math,time,os
from pathlib import Path
import numpy as np
from frozen224 import CityV6, SITES, H, DT, HALF, cityb, tracking_env
from stable_baselines3.common.monitor import Monitor
from functools import partial
from stable_baselines3.common.vec_env import SubprocVecEnv

def scene_boxes():
    out=[]
    for x,y,z,c,s,u,v,h,name in cityb.geo:
        assert abs(c*s)<1.e-6
        out.append([x,y,z,abs(c)*u+abs(s)*v,abs(s)*u+abs(c)*v,h])
    return np.asarray(out+[[x,y,3.62,HALF,HALF,3.62] for x,y in SITES],dtype=np.float64)

class CWorld(CityV6):
    def __init__(self,path,split,teacher=True):
        assert split in ('train','val')
        super().__init__(Path(path).resolve(),split)
        self.teacher=teacher
        self.reward_id="V5-HV-no-clearance"
        assert self.stage=='B' and not self.transverse_clearance_shaping
        assert math.isclose(tracking_env.HORIZONTAL_FOV_HALF_RAD,math.pi/4)
        assert self.camera_x==.27 and self.max_vertical_speed_mps==.8
        assert tracking_env.COLLISION_PENALTY==5. and tracking_env.TOLERANCE==.5

    def step(self,action):
        old=self.sim_stamp
        prev=self.image_stamp
        k=self.elapsed
        with self.condition:
            _,p,t=self.poses[-1]
            if self.teacher:
                # Pose format x,y,yaw,z. Future poses for supervision only.
                aux=np.zeros(85,dtype=np.float64)
                aux[:4]=p.x,p.y,p.yaw,p.z
                n=min(20,H-k)
                aux[4]=n
                aux[5:5+4*n]=self.path[k+1:k+n+1].reshape(-1)
        obs,r,term,trunc,info=super().step(action)
        if self.image_stamp<=prev or self.image_stamp>self.sim_stamp+8 or abs(self.sim_stamp-old-50_000_000)>10:
            raise RuntimeError(('clock',self.elapsed,self.image_stamp-prev,self.sim_stamp-old))
        assert self.elapsed==k+1<=H and (not trunc or self.elapsed==H)
        with self.condition:
            stamp,p,t=self.poses[-1]
            focus=bool(info['collision'] and any(old<s<=stamp and self.focus_name in
                (a.rsplit('::',1)[-1],b.rsplit('::',1)[-1]) for s,a,b in self.labels))
        if not term:
            if np.max(np.abs(self.path[self.elapsed,[0,1,3]]-[t.x,t.y,t.z]))>.03:
                raise RuntimeError('target path drift')
        # Independent assertion that the training wrapper uses only the V5 reward.
        expected=-5. if term else tracking_env.safe_effective_tracking_reward(
            info['visible'],info['valid'],info['distance'],info['bearing'],1.,
            target_gap_m=2.,vertical_center_score=info['vertical_center_score'])
        if abs(r-expected)>1e-6 or info.get('safety_factor',1.)!=1. or info.get('clearance_penalty',0.)!=0.:
            raise RuntimeError('unintended shaping')
        self.nvalid+=int(info['valid'])
        info.update(route_id=int(self.active_id),route_seed=self.route_key,route_mode=self.route_label,
            focus_hit=focus,valid_steps=self.nvalid,boundary=bool(self.outside(p)),reward_id=self.reward_id,
            is_success=bool(trunc and not term and self.nvalid>=760))
        if self.teacher: info['_label_only']=aux
        return obs,float(r),term,trunc,info

def make_one(directory,index):
    time.sleep(index*.7)
    d=Path(directory)/('env-%02d'%index)
    env=CWorld(d,'train')
    return Monitor(env,str(d/'episodes'),info_keywords=('route_id','route_seed','route_mode','collision',
                    'focus_hit','boundary','valid_steps','is_success'))

def training_env(path,n):
    return SubprocVecEnv([partial(make_one,str(path),i) for i in range(n)],start_method='spawn')
