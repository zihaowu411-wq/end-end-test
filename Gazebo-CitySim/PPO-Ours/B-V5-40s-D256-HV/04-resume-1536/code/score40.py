from statistics import mean
import math,hashlib,numpy as np
from v5ppo import H, MIN_FRAMES
from cityb import blocked

def trial(e,policy,i):
    a,b=e.bank["starts"][i],e.bank["poses"][i]
    scenario_sha=hashlib.sha256(np.ascontiguousarray(np.r_[a,b.ravel()],dtype="<f8").tobytes()).hexdigest()
    seed=int(e.bank["seeds"][i])
    obs,info=e.reset(seed=seed,options={"route_id":i})
    assert e.active_id==i and e.duration==H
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
    for j in range(1,H+1):
        before=e.image_stamp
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
        failure=collision or boundary or distance_event or (done and j<H) or (trunc and j<H)
        delta=np.array([t.x-p.x,t.y-p.y,t.z-p.z])
        c,s=math.cos(p.yaw),math.sin(p.yaw)
        x,y,z=c*delta[0]+s*delta[1]-e.camera_x,-s*delta[0]+c*delta[1],delta[2]
        los_origin=p
        fov=bool(x>0 and abs(y)<=x*tangent and abs(z)<=x*tangent*224/224)
        occluded=fov and bool(blocked(los_origin,t))
        visible=fov and not occluded
        gap=float(np.linalg.norm(delta))
        distances.append(abs(gap-2));altitudes.append(abs(delta[2]))
        vis+=visible;occ+=occluded;eff+=visible and 1.5<=gap<=2.5 and not failure
        if done or trunc or failure: break
    safe=(j==H and not failure)
    return dict(route_mode=e.route_label,route_id=i,route_seed=seed,scenario_sha256=scenario_sha,steps=j,success=safe and eff>=MIN_FRAMES,
                safe_complete=safe,etr=eff/H,visible=vis/H,occluded=occ/H,gap_mae_m=mean(distances),altitude_mae_m=mean(altitudes),
                collision=collision,boundary=boundary,distance_event=distance_event,early_stop=j<H,target_max_drift_m=drift)
