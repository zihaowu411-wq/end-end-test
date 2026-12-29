import json, math, os
from pathlib import Path
import numpy as np
from tracking_env import Pose
from urban_map import Urban, geo, blocked, envelope, S, near
from dvat.environment import OfficialTracking
ROOT=Path(__file__).resolve().parent
def distance(xy,boxes):
    c,s,u,v=[boxes[:,j,None] for j in (3,4,5,6)]
    x=xy[:,0][None,:]-boxes[:,0,None]
    y=xy[:,1][None,:]-boxes[:,1,None]
    return float(np.hypot(np.maximum(abs(c*x+s*y)-u,0),np.maximum(abs(-s*x+c*y)-v,0)).min())
def build_bank():
    boxes=np.asarray([b[:-1] for b in geo if b[2]+b[7]>=1.1],dtype=float)
    # Generate disjoint route IDs and sector centers for each split.
    centers={"train":[(0,-23.5),(-23.5,0),(23.5,0),(0,23.5)],"val":[(-23.5,-23.5),(23.5,23.5)],"test":[(-23.5,23.5),(23.5,-23.5),(0,0)]}
    for n,(split,sites) in enumerate(centers.items()):
        poses=[]; starts=[]; minimum=[]; seeds=[]
        wanted={"train":512,"val":48,"test":100}[split]
        for i in range(wanted):
            seed=730000+n*10000+i
            rng=np.random.default_rng(seed)
            for trial in range(160):
                speeds=np.repeat(rng.uniform(.6,.95,4),60)
                turns=[]; sg=rng.choice((-1,1))
                while len(turns)<240:
                    k=int(rng.integers(60,81))
                    turns.extend([sg*np.deg2rad(rng.uniform(20,100))/k]*k)
                    sg=-sg
                turns=np.asarray(turns[:240]); a=np.r_[0,turns.cumsum()]
                x=rng.uniform(-math.pi,math.pi); a+=x; mid=a[:-1]+turns/2
                scale=np.sinc(turns/(2*math.pi))
                xy=np.column_stack([np.r_[0,np.cumsum(np.cos(mid)*speeds*.05*scale)],np.r_[0,np.cumsum(np.sin(mid)*speeds*.05*scale)]])
                ref=xy-2*np.column_stack([np.cos(a),np.sin(a)])
                u=np.concatenate([xy,ref],axis=0)
                loc=np.asarray(sites[i%len(sites)])+rng.uniform(-1.5,1.5,2)
                shift=loc-(u.max(0)+u.min(0))/2
                points=u+shift
                if np.max(abs(points-loc))>7.5: continue
                clearance=distance(points,boxes)
                if clearance<1.35:continue
                amp=rng.uniform(.9,1.1)*rng.choice((-1,1))
                z=3+amp*np.sin(math.tau*np.arange(241)*.05/rng.uniform(10,14))
                p=(*points[241],a[0]+rng.uniform(-.10,.10),3.)
                path=np.column_stack([points[:241],a,z])
                if blocked(Pose(*p),Pose(*path[0])) or any(envelope(Pose(*q)) for q in path):continue
                poses.append(path);starts.append(p);minimum.append(clearance);seeds.append(seed)
                break
            else:raise RuntimeError((split,i))
        np.savez_compressed(ROOT/(split+".npz"),poses=poses,starts=starts,clearance=minimum,seeds=seeds)
        print(split,len(poses),min(minimum),flush=True)

class CityBCore(Urban):
    def __init__(self,*a,split="train",**kw):
        with np.load(ROOT/(split+".npz"),allow_pickle=False) as f:
            self.bank={k:f[k] for k in f.files}
        self.split=split
        super().__init__(*a,**kw)
    def reset(self,*,seed=None,options=None):
        self.labels.clear()
        self.route_id=None if options is None else options.get("route_id")
        result=super().reset(seed=seed,options=options)
        self.target_altitudes=self.path[:,3]
        return result
    def tracking_start(self,rng):
        idx=int(rng.integers(len(self.bank["poses"]))) if self.route_id is None else int(self.route_id)
        self.active_id=idx
        self.path=self.bank["poses"][idx]
        return Pose(*self.bank["starts"][idx]),Pose(*self.path[0])
    def next_target_pose(self,target):
        q=Pose(*self.path[self.elapsed+1])
        self.target_vertical_speed=(q.z-target.z)/.05
        return q
    def target_occluded(self,cx,cy,target):
        with self.condition:
            if not self.poses:return False
            p=self.poses[-1][1]
        return bool(blocked(p,target))
    def outside(self,p):
        return max(abs(p.x),abs(p.y))>49.5 or self.outside_altitude(p)
    def measure(self,p,t,collided):
        x=super().measure(p,t,collided)
        x["route_checkpoints_reached"]=0
        x["city_route_id"]=getattr(self,"active_id",-1)
        return x

class CityDvat(OfficialTracking,CityBCore):
    pass

def make(kind,directory,split="train",rtf=30):
    cls=CityDvat if kind=="dvat" else CityBCore
    return cls(S.parent/"one_pillar.sdf",Path(directory),stage="B",rtf=rtf,tracking_reward="safe-effective-tracking",target_gap_m=2.,camera_resolution=(256,144),split=split)

if __name__=="__main__":
    build_bank()
