import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from cityb import make, Pose, blocked, ROOT
from dvat.archive import digest
from dvat.physics import rotation
from dvat.policy import infer, load_actor

def dump(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

def trial(e,policy,kind,i):
    a,b=e.bank["starts"][i],e.bank["poses"][i]
    scenario_sha=hashlib.sha256(np.ascontiguousarray(np.r_[a,b.ravel()],dtype="<f8").tobytes()).hexdigest()
    seed=int(e.bank["seeds"][i])
    obs,info=e.reset(seed=seed,options={"route_id":i})
    assert e.active_id==i and e.duration==240
    assert np.array_equal(e.path,b)
    with e.condition:
        _,p,t=e.poses[-1]
    assert np.max(np.abs(np.array([p.x,p.y,p.z])-a[[0,1,3]]))<=.02
    assert np.max(np.abs(np.array([t.x,t.y,t.z])-b[0,[0,1,3]]))<=.02
    assert abs(math.remainder(p.yaw-a[2],math.tau))<=.035
    assert abs(math.remainder(t.yaw-b[0,2],math.tau))<=.035
    assert e.image_stamp<=e.sim_stamp+8 and not blocked(p,t)
    tangent=math.tan(math.radians(35))
    state=None; eff=vis=occ=0; distances=[]; altitudes=[]; drift=0.; failure=False
    collision=boundary=distance_event=False
    for j in range(1,241):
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
        failure=collision or boundary or distance_event or (done and j<240) or (trunc and j<240)
        delta=np.array([t.x-p.x,t.y-p.y,t.z-p.z])
        if kind=="dvat":
            R=rotation(e.flight.attitude)
            x,y,z=delta@R-np.array([e.camera_x,0.,0.])
            origin=np.array([p.x,p.y,p.z])+e.camera_x*R[:,0]
            los_origin=Pose(origin[0]-e.camera_x*math.cos(p.yaw),origin[1]-e.camera_x*math.sin(p.yaw),p.yaw,origin[2])
        else:
            c,s=math.cos(p.yaw),math.sin(p.yaw)
            x,y,z=c*delta[0]+s*delta[1]-e.camera_x,-s*delta[0]+c*delta[1],delta[2]
            los_origin=p
        fov=bool(x>0 and abs(y)<=x*tangent and abs(z)<=x*tangent*144/256)
        occluded=fov and bool(blocked(los_origin,t))
        visible=fov and not occluded
        gap=float(np.linalg.norm(delta))
        distances.append(abs(gap-2));altitudes.append(abs(delta[2]))
        vis+=visible;occ+=occluded;eff+=visible and 1.5<=gap<=2.5 and not failure
        if done or trunc or failure: break
    safe=(j==240 and not failure)
    return dict(route_id=i,route_seed=seed,scenario_sha256=scenario_sha,steps=j,success=safe and eff>=228,
                safe_complete=safe,etr=eff/240,visible=vis/240,occluded=occ/240,gap_mae_m=mean(distances),altitude_mae_m=mean(altitudes),
                collision=collision,boundary=boundary,distance_event=distance_event,early_stop=j<240,target_max_drift_m=drift)
def summary(rows):
    fields=("success","safe_complete","etr","visible","occluded","gap_mae_m","altitude_mae_m","collision","boundary","distance_event","early_stop","steps")
    return {k:mean(r[k] for r in rows) for k in fields}
def evaluate(e,model,kind,device,folder,n):
    folder.mkdir()
    obj=load_actor(model,e,device) if kind=="dvat" else RecurrentPPO.load(model,device=device)
    rows=[]
    with (folder/"episodes.jsonl").open("x") as f:
        for i in range(n):
            r=trial(e,obj,kind,i)
            rows.append(r)
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
    report=dict(kind=kind,model=str(model),model_sha256=digest(model),count=n,summary=summary(rows),rows=rows)
    dump(folder/"report.json",report)
    return report
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    models={
        "ppo": sorted((ROOT/"train-ppo").glob("checkpoint-*.zip"))+[ROOT/"train-ppo/final.zip"],
        "dvat":sorted((ROOT/"train-dvat").glob("step-*/actor.pt")),
    }
    reports={}
    for kind,choices in models.items():
        if a.smoke:
            model=ROOT/("pilot-ppo-attempt2/final.zip" if kind=="ppo" else "pilot-dvat/step-0000000004/actor.pt")
        else:
            if not (ROOT/"BOTH_TRAINING_FINISHED").exists():raise RuntimeError("both training jobs must finish first")
            if len(choices)!=6+(kind=="ppo") or not all(w.is_file() for w in choices):raise RuntimeError((kind,choices))
            e=make(kind,out/(kind+"-val-sim"),"val")
            try:
                rank=[]
                for j,w in enumerate(choices):
                    r=evaluate(e,w,kind,a.device,out/(kind+f"-val-{j:02}"),len(e.bank["seeds"]))
                    k=r["summary"]
                    rank.append(((k["success"],k["etr"],k["safe_complete"],-k["collision"],k["visible"],-j),w,r))
                _,model,winner=max(rank)
                dump(out/(kind+"-selection.json"),{"selected":str(model),"sha256":winner["model_sha256"],"validation":[{"model":r["model"],"summary":r["summary"]} for _,_,r in rank]})
            finally:
                e.close()
        e=make(kind,out/(kind+"-test-sim"),"val" if a.smoke else "test")
        try:
            reports[kind]=evaluate(e,model,kind,a.device,out/kind,1 if a.smoke else len(e.bank["seeds"]))
        finally:
            e.close()
    x,y=[reports[k]["rows"] for k in ("ppo","dvat")]
    assert len(x)==len(y)==(1 if a.smoke else 100)
    keys=["route_id","route_seed","scenario_sha256"]
    assert all(all(xi[k]==yi[k] for k in keys) for xi,yi in zip(x,y))
    dump(out/"COMPARISON.json",dict(smoke=a.smoke,count=len(x),ppo=reports["ppo"]["summary"],dvat=reports["dvat"]["summary"],
                                    models={k:{"model":v["model"],"sha256":v["model_sha256"]} for k,v in reports.items()}))
if __name__=="__main__":
    main()
