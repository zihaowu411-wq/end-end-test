"""Compare every reward to the original FreeFlightC1QuadTracking.step, offline.
The oracle replays measured poses, not images. No policy inference or training."""
import math,json,os
from pathlib import Path
import numpy as np
import tracking_env as te
import quad_tracking_env as qe
from v6 import ROOT,REWARD_ID,SITES,H,digest
class Reference(qe.FreeFlightC1QuadTracking):
    """Adapt the original C1 simulator I/O and geometry to our recorded CitySim frames.
    Reward, measurement, finite-horizon semantics and shaping steps are inherited.
    """
    def __init__(self,center,half,yaw):
        self.stage="C1"
        self.elapsed=0
        self.duration=H
        self.target_gap_m=2.
        self.camera_resolution=(256,144)
        self.tracking_reward=te.SAFE_EFFECTIVE_TRACKING
        self.remove_pillar=False
        self.image_stamp=self.sim_stamp=0
        self.smooth_c1_route=False
        self.c1_pillar_count=1
        self.pillar_center=tuple(center)
        self.half=tuple(half)
        self.episode_pillar_centers=(self.pillar_center,)
        self.route_side=0
        self.target=self.pursuer=None
        self.target_vertical_speed=0.
        self.crossing_steps=()
        self.first_crossing_direction=0
        self.transverse_clearance_shaping=True
        self.transverse_shaping=qe.TransverseClearanceShaping(
            yaw,self.pillar_center,self.half,math.hypot(*self.collision_half_size))
    def target_command(self):return 0,0
    def drive(self,*a,**kw):pass
    def observation(self):return None
    def outside(self,p):return self.boundary
    def target_occluded(self,*args):return bool(self.row[10])
    def advance_motion(self):
        return te.Pose(*self.row[:4],*self.row[26:28]),te.Pose(*self.row[4:8]),self.collision
    def minimum_pillar_clearance(self,p):
        return te.pillar_clearance(p,self.pillar_center,self.collision_half_size,
                                   pillar_half_size=self.half)

def main():
    parent=Path(os.environ["CITYSIM_ROOT"])/"checkpoints/B-640.zip"
    assert digest(parent)==json.loads(parent.with_suffix(".json").read_text())["sha256"]
    out=dict(model=digest(parent),reward_id=REWARD_ID,gamma=te.GAMMA,frames=0,episodes=0,
             max_abs_error=0.,timeouts=0,collisions=0,active_shaping_steps=0,modified_clearance_steps=0,
             files={Path(m.__file__).name:digest(m.__file__) for m in [te,qe]})
    assert out["files"]=={"tracking_env.py":"b1338a3aa404293a4df09dfff40e514e3875e863402c08236337438ed579dc07",
                         "quad_tracking_env.py":"eb698f2cddc2462672dc25c3e9d0cd8211be8125aebce6e43fd48b779b5e351d"}
    trials=sorted((ROOT/"runs").glob("*[0-9]/*.json"))
    val=np.load(ROOT/"routes/val.npz",allow_pickle=False)
    assert len(trials)==64
    for file in trials:
        report=json.loads(file.read_text())
        assert report["reward_id"]==REWARD_ID
        with np.load(file.with_suffix(".npz")) as f:
            center,half=report["center"],report["half"]
            if report["mode"].startswith("building"):
                # Independently recover oriented CitySim bounds via V5 geometry.
                with np.load(Path(os.environ["V5"])/"tools/city.npz") as geo:
                    j=geo["collision_names"].tolist().index(report["object_name"])
                    box=geo["collision"][j,:,:2]
                assert np.allclose(center,box.mean(0),rtol=0,atol=1e-6)
                assert np.allclose(half,(box[1]-box[0])/2,rtol=0,atol=2e-6)
            else:
                assert tuple(center)==SITES[report["site"]] and tuple(half)==(.17,.17)
            ref=Reference(center,half,float(f["start_yaw"]))
            rows=f["rows"]
            expected=val["poses"][report["id"],1:len(rows)+1,:]
            assert np.max(abs(rows[:,[4,5,7]]-expected[:,[0,1,3]]))<1e-5
            assert rows.shape==(report["steps"],28)
        for k,row in enumerate(rows,1):
            final=k==len(rows)
            ref.row=row
            ref.collision=final and report["collision"]
            ref.boundary=final and report["boundary"]
            _,r,term,trunc,info=ref.step(row[15:19])
            assert term==final and not trunc
            assert bool(info.get("time_limit"))==(final and report["time_limit"])
            assert info["valid"]==row[8] and info["visible"]==row[9]
            err=max(abs(r-row[14]),abs(info["safety_factor"]-row[20]),
                    abs(info["unshaped_reward"]-row[19]),abs(info["transverse_potential"]-row[21]),
                    abs(info["transverse_shaping_reward"]-row[13]))
            assert abs(info["vertical_center_score"]-row[22])<1e-9
            assert err<1e-9,(file,k,err)
            out["max_abs_error"]=max(out["max_abs_error"],float(err))
            out["frames"]+=1
            out["active_shaping_steps"]+=int(abs(row[13])>1e-10)
            out["modified_clearance_steps"]+=int(row[20]<1)
        assert info["transverse_potential"]==0.
        out["timeouts"]+=int(report["time_limit"])
        out["collisions"]+=int(report["collision"])
        out["episodes"]+=1
    print(json.dumps(out,indent=2))
    assert out["episodes"]==64 and out["timeouts"]>=32 and out["active_shaping_steps"]>0
    (ROOT/"runs/check").mkdir(exist_ok=True)
    (ROOT/"runs/check/check.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main()
