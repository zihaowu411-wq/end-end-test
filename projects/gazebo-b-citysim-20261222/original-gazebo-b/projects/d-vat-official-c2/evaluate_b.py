"""Stage B paired evaluation, isolated from the frozen official C2 code."""
import argparse, hashlib, json, math, sys
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from dvat.archive import digest, unpack
from dvat.config import SOURCE_SHA, GAP, WIDTH, HEIGHT
from dvat.environment import make_env, xyz
from dvat.physics import rotation
from dvat.policy import infer, load_actor
from sb3_contrib import RecurrentPPO

PPO_SHA="d5cbb22e49c20482f6a9fb9e04cec4273bd50df77befb55cfc28994142422b53"
def dump(p, x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def episode(env, seed, act, kind):
    obs,_=env.reset(seed=seed)
    assert env.duration==240 and env.stage=="B"
    with env.condition:
        _,p,t=env.poses[-1]
    a=np.concatenate([xyz(p),xyz(t),[p.yaw,t.yaw],env.target_altitudes,env.target_speeds,env.target_turn_rates])
    traj=hashlib.sha256(np.ascontiguousarray(a,dtype="<f8").tobytes()).hexdigest()
    state=None
    hist_valid=hist_visible=valid=visible=0
    gap=[];alt=[]
    tangent=math.tan(math.radians(35))
    for j in range(240):
        if kind=="dvat": action=infer(act,obs["rgb"])
        else: action,state=act.predict(obs,state=state,episode_start=np.array([j==0]),deterministic=True)
        obs,r,done,trunc,info=env.step(action)
        assert not info["occluded"], "Stage B may not contain obstacle occlusion"
        hist_visible+=bool(info["visible"]);hist_valid+=bool(info["valid"])
        boundary=bool(info.get("outside_boundary",False))
        real_visible=bool(info["visible"])
        if kind=="dvat":
            delta=np.array([info["target_x"]-info["x"],info["target_y"]-info["y"],info["target_z"]-info["z"]])
            x,y,z=delta@rotation(env.flight.attitude)-np.array([env.camera_x,0.,0.])
            real_visible=bool(x>0 and abs(y)<=x*tangent and abs(z)<=x*tangent*HEIGHT/WIDTH)
        elif done and not info["collision"]:
            boundary=True
        distance_event=info.get("distance_event","")
        failed=bool(info["collision"] or boundary or distance_event)
        visible+=real_visible
        valid+=real_visible and abs(info["distance"]-GAP)<=0.5 and not failed
        gap.append(abs(info["distance"]-GAP));alt.append(abs(info["z"]-info["target_z"]))
        if done or trunc:break
    steps=j+1
    complete=steps==240 and not failed
    return dict(seed=seed,target_profile_sha256=traj,steps=steps,horizon=240,
                success=complete and valid>=228,safe_complete=complete,
                valid_rate=valid/240,visibility=visible/240,
                legacy_geometry_valid_rate=hist_valid/240,legacy_geometry_visibility=hist_visible/240,
                gap_mae_m=mean(gap),altitude_mae_m=mean(alt),collision=bool(info["collision"]),
                boundary=boundary,distance_event=distance_event)

def summaries(rows):
    return {k:mean(r[k] for r in rows) for k in ("success","safe_complete","valid_rate","visibility","gap_mae_m","altitude_mae_m","collision","boundary","legacy_geometry_valid_rate","steps")}

def run(kind,model,seeds,out):
    out.mkdir()
    cached = sys.modules.get("quad_tracking_env")
    engine = Path(cached.__file__).resolve().parent.parent if cached else unpack(out)
    assert engine.name == "gazebo-occlusion-one-pillar"
    if kind=="dvat": env=make_env(engine,out/"sim","B")
    else:
        source=engine/"visual-tracking"
        sys.path.insert(0,str(source))
        import tracking_env as base,quad_tracking_env as quad
        assert Path(quad.__file__).resolve().parent==source
        env=quad.FreeFlightQuadTracking(source.parent/"one_pillar.sdf",out/"sim",stage="B",rtf=30,
            camera_resolution=(WIDTH,HEIGHT),target_gap_m=GAP,tracking_reward=base.SAFE_EFFECTIVE_TRACKING)
    rows=[]
    try:
        act=load_actor(model,env,"cuda") if kind=="dvat" else RecurrentPPO.load(model,device="cuda")
        with (out/"episodes.jsonl").open("x") as f:
            for seed in seeds:
                r=episode(env,seed,act,kind)
                rows.append(r);print(json.dumps(r,allow_nan=False),file=f,flush=True)
    finally:
        env.close()
    report=dict(method=kind,count=len(rows),model_sha256=digest(model),source_sha256=SOURCE_SHA,
                summary=summaries(rows),rows=rows,success_rule="240 steps, no terminal failure, >=228 valid frames; distance 1.5-2.5 m and in actual camera FOV; early remainder invalid")
    dump(out/"report.json",report)
    return report

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--mode",choices=["preflight","compare"],required=True)
    a.add_argument("--root",required=True,type=Path)
    a.add_argument("--ppo",required=True,type=Path)
    x=a.parse_args()
    torch.set_num_threads(1)
    assert digest(x.ppo)==PPO_SHA
    if x.mode=="preflight":
        out=x.root/"preflight-eval";out.mkdir()
        d=run("dvat",x.root/"smoke2/step-0000000004/actor.pt",[28400],out/"dvat")
        p=run("ppo",x.ppo,[28400],out/"ppo")
        assert p["rows"][0]["target_profile_sha256"]==d["rows"][0]["target_profile_sha256"]
        assert p["rows"][0]["success"],p
        dump(out/"PASSED.json",dict(passed=True,dvat=d["summary"],ppo=p["summary"]))
        return
    out=x.root/"benchmark";out.mkdir()
    ck=sorted((x.root/"training").glob("step-*/actor.pt"))
    assert len(ck)==6,ck
    validation=[]
    for model in ck:
        q=run("dvat",model,list(range(81000,81008)),out/("validation-"+model.parent.name))
        validation.append((model,q["summary"]))
    model,_=max(validation,key=lambda t:(t[1]["success"],t[1]["valid_rate"],t[1]["safe_complete"],t[1]["visibility"],-int(t[0].parent.name.split("-")[1])))
    dump(out/"selection.json",dict(selected=model.parent.name,sha256=digest(model),
         candidates={m.parent.name:q for m,q in validation}))
    seeds=list(range(28400,28500))
    p=run("ppo",x.ppo,seeds,out/"ppo")
    d=run("dvat",model,seeds,out/"dvat")
    assert all(a["seed"]==b["seed"] and a["target_profile_sha256"]==b["target_profile_sha256"] for a,b in zip(p["rows"],d["rows"]))
    dump(out/"COMPARISON.json",dict(phase="B",paired_seeds=seeds,selected=model.parent.name,
         dvat=d["summary"],ppo=p["summary"],historical_20=dict(dvat=summaries(d["rows"][:20]),ppo=summaries(p["rows"][:20])),
         dvat_successes=sum(r["success"] for r in d["rows"]),ppo_successes=sum(r["success"] for r in p["rows"]),
         dvat_steps=1048560,ppo_steps=1048576,dvat_sha256=d["model_sha256"],ppo_sha256=p["model_sha256"]))
if __name__=="__main__":main()
