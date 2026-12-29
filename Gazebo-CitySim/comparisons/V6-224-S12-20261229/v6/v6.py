"""CitySim V6. CityBCore dynamics, separate fixed routes, street lamps and real building corners."""
import copy, hashlib, json, math
from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
import cityb
import tracking_env
from quad_tracking_env import TransverseClearanceShaping

ROOT = Path(__file__).resolve().parent
BANK = ROOT / "routes"
H = 800
DT = .05
HALF = .17
BODY = math.hypot(.25,.32)
SITES = [(x,y) for x in (-23.5,0.,23.5) for y in (-23.5,0.,23.5)]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def blocked_by_post(cx,cy,tx,ty,x,y):
    # Segment vs lamp collision box. Entire legal flight range is inside [0,7.24].
    lo, hi = 0.,1.
    for b,d in ((cx-x,tx-cx),(cy-y,ty-cy)):
        if abs(d)<1e-10:
            if abs(b)>HALF:
                return False
        else:
            a,c=(-HALF-b)/d,(HALF-b)/d
            lo,hi=max(lo,min(a,c)),min(hi,max(a,c))
            if lo>hi:
                return False
    return True

REWARD_ID="original-c1-safe-effective-transverse"
def focus_box(site,params):
    if params[4]!=90:
        return f"v6_lamp_{site}_collision",SITES[site],(HALF,HALF),SITES[site]
    return building_box(int(site),int(params[1]),int(params[2]))

@lru_cache(None)
def building_box(site,q,sign):
    f=np.array([(1,0),(0,1),(-1,0),(0,-1)][q])
    l=sign*np.array([-f[1],f[0]])
    corner=np.array(SITES[site])+3.75*(l-f)
    found=[]
    for x,y,z,c,s,u,v,h,name in cityb.geo:
        if not name.startswith(("thrift_shop_","salon_","law_office_")): continue
        assert abs(c*s)<1e-6
        half=(abs(c)*u+abs(s)*v,abs(s)*u+abs(c)*v)
        if np.max(abs((np.array([x,y])-corner)-np.array(half)*(l-f)))<1e-6:
            found.append((name,(x,y),tuple(map(float,half)),tuple(map(float,corner))))
    if len(found)!=1:raise ValueError((site,params,corner,found))
    return found[0]

class CityV6(cityb.CityBCore):
    def __init__(self,folder,split="train",*,bank=BANK):
        if split not in ("train","val","test"):
            raise ValueError(split)
        self.reward_id=REWARD_ID
        self.transverse_clearance_shaping=True
        assert (tracking_env.CONTROL_HZ,tracking_env.CAMERA_HZ)==(20,20)
        self.split = split
        path=Path(bank)/(split+".npz")
        self.bank_sha256=digest(path)
        m=json.loads((Path(bank)/"manifest.json").read_text())
        if self.bank_sha256!=m[split]["sha256"] or m["version"]!="V6" or m.get("obstacles")!="lamp+building":
            raise ValueError("V6 bank checksum failed")
        with np.load(path,allow_pickle=False) as d:
            self.bank={k:d[k] for k in d.files}
        assert self.bank["poses"].shape[1:]==(H+1,4)
        # Initialize the immediate base of CityBCore after selecting our own bank.
        # No mutation of V5 cityb.ROOT or the global Urban geometry list.
        cityb.Urban.__init__(self,cityb.S.parent/"one_pillar.sdf",Path(folder),
            stage="B",rtf=30,tracking_reward="safe-effective-tracking",
            target_gap_m=2.,camera_resolution=(256,144))
        assert self.observation_space.shape==(3,144,256) and self.action_space.shape==(4,)
        cam=ET.parse(Path(folder)/"world.sdf").find(".//sensor[@name='front_rgb']/camera")
        assert abs(float(cam.findtext("horizontal_fov"))-math.radians(70))<1e-4

    def build_world(self,template,output,rtf):
        super().build_world(template,output,rtf)
        tree=ET.parse(output)
        link=tree.find(".//model[@name='city_block']/link[@name='streets']")
        for tag,name in (("visual","lamp_post6"),("collision","lamp_post_6")):
            src=link.find(f"{tag}[@name='{name}']")
            if tag=="collision":
                assert np.allclose(np.fromstring(src.findtext("geometry/box/size"),sep=" "),[2*HALF,2*HALF,7.24])
            for idx,site in enumerate(SITES):
                new=copy.deepcopy(src)
                new.set("name",f"v6_lamp_{idx}_{tag}")
                pose=new.find("pose")
                pose.text=" ".join(map(str,site))+" "+" ".join(pose.text.split()[2:])
                link.append(new)
        tree.write(output,encoding="utf-8",xml_declaration=True)

    def tracking_start(self,rng):
        p,t=super().tracking_start(rng)
        self.duration=H
        self.site_id=int(self.bank["site"][self.active_id])
        self.focus_name,self.focus,self.half,self.corner=focus_box(self.site_id,self.bank["params"][self.active_id])
        assert self.focus_name==self.bank["object_name"][self.active_id]
        self.i0,self.i1=map(int,self.bank["window"][self.active_id])
        return p,t

    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self.transverse_shaping=TransverseClearanceShaping(
            info["yaw"],self.focus,self.half,math.hypot(*self.collision_half_size))
        self.route_key=int(self.bank["seeds"][self.active_id])
        self.route_label=str(self.bank["mode"][self.active_id])
        self.nvalid=0
        assert self.duration==H and self.elapsed==0
        return obs,info

    def target_occluded(self,cx,cy,target):
        return super().target_occluded(cx,cy,target) or any(
            blocked_by_post(cx,cy,target.x,target.y,x,y) for x,y in SITES)

    def measure(self,p,t,collided):
        # Base B omits occlusion. Test it here BEFORE computing reward and validity.
        info=super().measure(p,t,collided)
        info.update(self.vertical_center_measurement(p,t))
        cx=p.x+self.camera_x*math.cos(p.yaw)
        cy=p.y+self.camera_x*math.sin(p.yaw)
        occ=bool(info["visible"] and self.target_occluded(cx,cy,t))
        info.update(occluded=occ,visible=bool(info["visible"] and not occ),
                    valid=bool(info["valid"] and not occ))
        return info

    def step(self,action):
        start=self.sim_stamp
        before=self.image_stamp
        # Urban B supplies motion and RGB only. Discard its scalar reward.
        obs,_,term,trunc,info=super().step(action)
        if self.image_stamp<=before or self.image_stamp>self.sim_stamp+8:
            raise RuntimeError("Stale or unsynchronized RGB frame")
        assert self.duration==H and self.elapsed<=H and (not trunc or self.elapsed==H)
        with self.condition:
            stamp,p,t=self.poses[-1]
            focus_hit=bool(info["collision"] and any(start<s<=stamp and
                self.focus_name in (a.rsplit("::",1)[-1],b.rsplit("::",1)[-1]) for s,a,b in self.labels))
        # Use the original C1 oriented envelope and selected CitySim collision box.
        gap=tracking_env.pillar_clearance(p,self.focus,self.collision_half_size,
                                         pillar_half_size=self.half)
        factor=tracking_env.safe_tracking_clearance_factor(gap)
        base=-tracking_env.COLLISION_PENALTY if term else tracking_env.safe_effective_tracking_reward(
            info["visible"],info["valid"],info["distance"],info["bearing"],factor,
            target_gap_m=self.target_gap_m,vertical_center_score=info["vertical_center_score"])
        finished=bool(term or trunc)
        info.update(pillar_clearance_m=gap,safety_factor=factor,clearance_penalty=0.,
                    unshaped_reward=base,reward_id=REWARD_ID,focus_name=self.focus_name,
                    pillar_x=self.focus[0],pillar_y=self.focus[1])
        reward=base+self.transverse_shaping.step(info,finished)
        # Original RandomizedC1QuadTracking.step: zero terminal potential even
        # at the time limit. No SB3 time-limit bootstrapping at step 800.
        if trunc:
            info["time_limit"]=True
        info["target_speed"]=float(np.linalg.norm(self.path[self.elapsed,:2]-self.path[self.elapsed-1,:2])/DT)
        self.nvalid+=int(info["valid"])
        info.update(episode_duration_steps=H,route_id=int(self.active_id),
            route_mode=self.route_label,focus_hit=focus_hit,
            route_seed=self.route_key,v6_site=self.site_id,
            in_turn=self.i0<=self.elapsed<=self.i1,
            is_success=bool(trunc and not term and self.nvalid>=760))
        return obs,float(reward),finished,False,info

def make_env(folder,split="train"):
    from stable_baselines3.common.monitor import Monitor
    return Monitor(CityV6(folder,split),str(Path(folder)/"episodes"),
        info_keywords=("route_id","route_seed","route_mode","collision","focus_hit","in_turn","is_success"))

def train_factory(dest,index):
    return make_env(Path(dest)/f"sim-{index}","train")
