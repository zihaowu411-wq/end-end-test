import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from cityb import Pose, blocked, CityBCore
import cityb
from parity_city import CityVisualParity, S
from dvat.config import WIDTH, HEIGHT
from dvat.archive import digest
from dvat.physics import rotation
from dvat.policy import infer, load_actor

def dump(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

def trial(e,policy,kind,i,trace):
    a,b=e.bank["starts"][i],e.bank["poses"][i]
    scenario_sha=hashlib.sha256(np.ascontiguousarray(np.r_[a,b.ravel()],dtype="<f8").tobytes()).hexdigest()
    seed=int(e.bank["seeds"][i])
    obs,info=e.reset(seed=seed,options={"route_id":i})
    horizon=len(b)-1
    assert horizon in (240,300) and e.active_id==i and e.duration==horizon
    assert np.array_equal(e.path,b)
    with e.condition:
        _,p,t=e.poses[-1]
    assert np.max(np.abs(np.array([p.x,p.y,p.z])-a[[0,1,3]]))<=.02
    assert np.max(np.abs(np.array([t.x,t.y,t.z])-b[0,[0,1,3]]))<=.02
    assert abs(math.remainder(p.yaw-a[2],math.tau))<=.035
    assert abs(math.remainder(t.yaw-b[0,2],math.tau))<=.035
    assert e.image_stamp<=e.sim_stamp+8 and not blocked(p,t)
    tangent=math.tan(math.radians(45))
    state=None; eff=vis=occ=0; distances=[]; altitudes=[]; drift=0.; failure=False
    collision=boundary=distance_event=False
    for j in range(1,horizon+1):
        before=e.image_stamp
        if kind=="dvat":
            act=infer(policy,obs["rgb"])
        else:
            act,state=policy.predict(obs,state=state,episode_start=np.array([j==1]),deterministic=True)
        obs,_,done,trunc,info=e.step(act)
        if e.image_stamp<=before or e.image_stamp>e.sim_stamp+8:
            raise RuntimeError((i,j,"invalid camera step",before,e.image_stamp,e.sim_stamp))
        with e.condition:
            _,p,t=e.poses[-1]
        collision=bool(info["collision"])
        drift=max(drift,float(np.linalg.norm(b[j,[0,1,3]]-[t.x,t.y,t.z])))
        if drift>.03 and not collision:
            raise RuntimeError((i,j,"target drift",drift))
        boundary=bool(e.outside(p))
        distance_event=bool(info.get("distance_event"))
        failure=collision or boundary or distance_event or (done and j<horizon) or (trunc and j<horizon)
        delta=np.array([t.x-p.x,t.y-p.y,t.z-p.z])
        if kind=="dvat":
            R=rotation(e.flight.attitude)
            trace.append((delta@R).copy())
            x,y,z=delta@R-np.array([e.camera_x,0.,0.])
            origin=np.array([p.x,p.y,p.z])+e.camera_x*R[:,0]
            los_origin=Pose(origin[0]-e.camera_x*math.cos(p.yaw),origin[1]-e.camera_x*math.sin(p.yaw),p.yaw,origin[2])
        else:
            c,s=math.cos(p.yaw),math.sin(p.yaw)
            x,y,z=c*delta[0]+s*delta[1]-e.camera_x,-s*delta[0]+c*delta[1],delta[2]
            los_origin=p
        fov=bool(x>0 and abs(y)<=x*tangent and abs(z)<=x*tangent*HEIGHT/WIDTH)
        occluded=fov and bool(blocked(los_origin,t))
        visible=fov and not occluded
        gap=float(np.linalg.norm(delta))
        distances.append(abs(gap-2));altitudes.append(abs(delta[2]))
        vis+=visible;occ+=occluded;eff+=visible and 1.5<=gap<=2.5 and not failure
        if done or trunc or failure: break
    safe=(j==horizon and not failure)
    return dict(route_id=i,route_seed=seed,scenario_sha256=scenario_sha,steps=j,planned_steps=horizon,success=safe and eff>=math.ceil(.95*horizon),
                safe_complete=safe,etr=eff/horizon,visible=vis/horizon,occluded=occ/horizon,gap_mae_m=mean(distances),altitude_mae_m=mean(altitudes),
                collision=collision,boundary=boundary,distance_event=distance_event,early_stop=j<horizon,target_max_drift_m=drift)
def summary(rows):
    fields=("success","safe_complete","etr","visible","occluded","gap_mae_m","altitude_mae_m","collision","boundary","distance_event","early_stop","steps")
    return {k:mean(r[k] for r in rows) for k in fields}
def evaluate(e,model,kind,device,folder,n):
    folder.mkdir()
    (folder/"traces").mkdir()
    obj=load_actor(model,e,device) if kind=="dvat" else RecurrentPPO.load(model,device=device)
    rows=[]
    with (folder/"episodes.jsonl").open("x") as f:
        for i in range(n):
            trace=[]
            r=trial(e,obj,kind,i,trace)
            a=np.asarray(trace,dtype=np.float64)
            assert a.shape==(r['steps'],3) and np.isfinite(a).all()
            np.save(folder/'traces'/f'route-{i:03d}.npy',a,allow_pickle=False)
            rows.append(r)
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
    report=dict(kind=kind,model=str(model),model_sha256=digest(model),count=n,summary=summary(rows),rows=rows)
    dump(folder/"report.json",report)
    return report

ROOT=Path(__file__).resolve().parent
BASE=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA")
class FrozenVisualParityEval(CityVisualParity):
    def tracking_start(self,rng):
        initial=CityBCore.tracking_start(self,rng)
        self.duration=len(self.path)-1
        assert self.duration in (240,300)
        return initial
def main():
    p=argparse.ArgumentParser(description="Frozen final model descriptive academic simulation; never trains.")
    p.add_argument("--dataset",required=True,choices=("independent15","historical12"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a=p.parse_args()
    assert (ROOT/"FORMAL_FINISHED").is_file(), "Training completion marker required"
    weights=ROOT/"formal/step-0001048560/actor.pt"
    assert weights.is_file(), "Final frozen actor missing"
    bankroot=ROOT/"scenes" if a.dataset=="independent15" else BASE/"input/citysim-b"
    horizon=300 if a.dataset=="independent15" else 240
    with np.load(bankroot/"test.npz",allow_pickle=False) as f:
        assert f["poses"].shape==(100,horizon+1,4)
        assert len(np.unique(f["seeds"]))==100
    cityb.ROOT=bankroot
    out=a.output.resolve()
    assert out.is_relative_to(ROOT) and not out.exists()
    out.mkdir()
    meta={"dataset":a.dataset,"bank_sha256":digest(bankroot/"test.npz"),"actor_sha256":digest(weights),"planned_steps":horizon,"camera_width":WIDTH,"camera_height":HEIGHT,"horizontal_fov_deg":90,"native_camera_metrics":True,"historical_note":"Historical12 uses same frozen route identities, but a different observation configuration than archived original models. This is descriptive, not strictly matched protocol.","selection":"final only; frozen before testing"}
    meta.update(trace_schema="one row per actual step, body-centered relative XYZ in metres; same delta and attitude as existing evaluator; no extra state/action input", trace_reference="existing audited D-VAT relative body-position convention")
    dump(out/"protocol.json",meta)
    torch.set_num_threads(1)
    env=FrozenVisualParityEval(S.parent/"one_pillar.sdf",out/"sim",stage="B",rtf=30,tracking_reward="safe-effective-tracking",target_gap_m=2.,camera_resolution=(WIDTH,HEIGHT),split="test")
    try:
        result=evaluate(env,weights,"dvat",a.device,out/"episodes",100)
        assert all(r["planned_steps"]==horizon for r in result["rows"])
        dump(out/"SUMMARY.json",dict(protocol=meta,count=100,summary=result["summary"],model_sha256=result["model_sha256"]))
    finally:
        env.close()
if __name__=="__main__":
    main()
