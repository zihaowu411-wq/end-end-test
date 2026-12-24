import os,json,argparse
from pathlib import Path
import numpy as np
from v6 import CityV6,H,DT,digest,REWARD_ID
from design import route,actions
def run(env,i,policy,out,capture=None):
    obs,initial=env.reset(seed=10000+i,options={"route_id":i})
    args=env.bank["params"][i].tolist()
    args[0]=int(args[0])
    tgt,ref,win=route(*args)
    assert np.allclose(tgt,env.path)
    witness=actions(ref)
    if policy is None:
        assert abs(witness).max()<=1+1e-7
    state=None
    rows=[]
    for j in range(H):
        if policy is None:
            a=witness[j]
        else:
            a,state=policy.predict(obs,state=state,episode_start=np.array([j==0]),deterministic=True)
        obs,r,term,trunc,b=env.step(a)
        if capture is not None:capture.frame(obs)
        if (i<4 or 16<=i<32) and (j+1 in [win[0]-30,win[0],win[0]+18,win[0]+33,win[0]+49,win[0]+76,win[1]] or term):
            from PIL import Image
            Image.fromarray(obs.transpose(1,2,0)).save(out/f"{i}-{j+1}.png")
        with env.condition:
            _,p,t=env.poses[-1]
        rows.append([p.x,p.y,p.yaw,p.z,t.x,t.y,t.yaw,t.z,b["valid"],b["visible"],b["occluded"],b["distance"],b["pillar_clearance_m"],b["transverse_shaping_reward"],r,*a,b["unshaped_reward"],b["safety_factor"],b["transverse_potential"],b["vertical_center_score"],b["transverse_side_weight"],b["bearing"],b["transverse_gap_m"],p.roll,p.pitch])
        assert not trunc and b["reward_id"]==REWARD_ID
        if term:
            assert b["transverse_potential"]==0. and (b["collision"] or env.outside(p) or b.get("time_limit"))
            break
    data=np.array(rows)
    np.savez_compressed(out/f"{i}.npz",rows=data,start_yaw=initial["yaw"])
    drift=float(np.abs(data[:,[4,5,7]]-tgt[1:len(data)+1,[0,1,3]]).max())
    x,y=env.corner
    ds=np.hypot(data[:,0]-x,data[:,1]-y)
    k=ds.argmin()
    report=dict(split=env.split,id=i,reward_id=REWARD_ID,policy="witness" if policy is None else "frozen",steps=len(data),turn=np.array(win).tolist(),success=b["is_success"],collision=bool(b["collision"]),focus_hit=b["focus_hit"],mode=b["route_mode"],object_name=env.focus_name,center=env.focus,half=env.half,corner=env.corner,boundary=bool(env.outside(p)),at_turn=bool(b["in_turn"]),valid=int(data[:,8].sum()),occluded=int(data[:,10].sum()),min_d=round(float(ds[k]),3),closest_xy=[round(float(data[k,0]-x),3),round(float(data[k,1]-y),3)],drift=drift,base_total=float(data[:,19].sum()),reward_total=float(data[:,14].sum()),time_limit=bool(b.get("time_limit",False)),labels=env.labels[-3:] if b["collision"] else [],site=env.site_id,bank=env.bank_sha256)
    if capture is not None:capture.finish(report)
    (out/f"{i}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("bank","split","reward_id","policy")}),flush=True)
    assert drift<1e-4
    if policy is None:
        assert report["success"] and np.max(abs(data[:,[0,1,3]]-ref[1:,[0,1,3]]))<.01
if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("split")
    pa.add_argument("folder",type=Path)
    pa.add_argument("ids",type=int,nargs="+")
    pa.add_argument("--film",type=Path)
    pa.add_argument("--witness",action="store_true")
    pa.add_argument("--model",type=Path,default=Path(os.environ["CITYSIM_ROOT"])/"checkpoints/B-640.zip")
    a=pa.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    model=None
    if not a.witness:
        import torch
        from sb3_contrib import RecurrentPPO
        torch.set_num_threads(1)
        model=RecurrentPPO.load(a.model,device="cuda")
        assert model.observation_space.shape==(3,144,256) and model.action_space.shape==(4,)
        (a.folder/"model.sha256").write_text(digest(a.model)+"\n")
    from record import Filmed,Capture
    if a.film:assert model is not None
    e=(Filmed if a.film else CityV6)(a.folder/"sim",a.split)
    try:
        for i in a.ids:
            capture=Capture(e,i,a.film,digest(a.model)) if a.film else None
            run(e,i,model,a.folder,capture)
    finally:
        e.close()
