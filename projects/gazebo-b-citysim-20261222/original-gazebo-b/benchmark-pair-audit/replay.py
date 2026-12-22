import json,sys
from pathlib import Path
from math import remainder,tau
from statistics import mean
root=Path(__file__).resolve().parent.parent
out=Path(__file__).resolve().parent
src=root/"projects/d-vat-official-c2"
sys.path.insert(0,str(src))
from dvat.archive import digest
envsource=root/"benchmark/validation-step-0000174768/snapshot/gazebo-occlusion-one-pillar/visual-tracking"
sys.path.insert(0,str(envsource))
import quad_tracking_env
scope={"__name__":"pair_audit"}
source=(src/"evaluate_b.py").read_text()
key="    obs,_=env.reset(seed=seed)"
assert source.count(key)==1
source=source.replace(key,"""    captured=[]
    original=env.tracking_start
    def record(rng):
        pair=original(rng)
        captured.extend(float(getattr(p,k)) for p in pair for k in ("x","y","z","yaw"))
        return pair
    env.tracking_start=record
    try:
        obs,_=env.reset(seed=seed)
    finally:
        env.tracking_start=original
    assert len(captured)==8
    with env.condition:
        _,ep,et=env.poses[-1]
    measured=[float(getattr(p,k)) for p in (ep,et) for k in ("x","y","z","yaw")]
    planned_arrays=[v.tolist() for v in (env.target_altitudes,env.target_speeds,env.target_turn_rates)]
""")
key="                legacy_geometry_valid_rate=hist_valid/240"
assert source.count(key)==1
source=source.replace(key,"                commanded_start=captured, observed_start=measured, target_arrays=planned_arrays,\n"+key)
exec(compile(source,str(src/"evaluate_b.py"),"exec"),scope)
scope["torch"].set_num_threads(1)
seeds=list(range(28400,28500))
ppo=Path("/root/autodl-tmp/repos/end-end-test/projects/3d-to-3d/history/2026-11-27/3d-c1-c2/stage-b-512/final.zip")
select=json.loads((root/"benchmark/selection.json").read_text())
actor=root/"training"/select["selected"]/"actor.pt"
assert digest(ppo)==scope["PPO_SHA"] and digest(actor)==select["sha256"]
p=scope["run"]("ppo",ppo,seeds,out/"ppo")
d=scope["run"]("dvat",actor,seeds,out/"dvat")
stats={}
for x,y in zip(p["rows"],d["rows"]):
    s=x["seed"]
    assert s==y["seed"] and x["commanded_start"]==y["commanded_start"] and x["target_arrays"]==y["target_arrays"],s
    deltas=[abs(remainder(a-b,tau)) if i%4==3 else abs(a-b) for i,(a,b) in enumerate(zip(x["observed_start"],y["observed_start"]))]
    stats[s]={"max_position_axis_m":max(deltas[i] for i in (0,1,2,4,5,6)),"max_yaw_rad":max(deltas[3],deltas[7])}
worst={k:max(x[k] for x in stats.values()) for k in next(iter(stats.values()))}
scope["dump"](out/"PAIR_AUDIT.json",dict(samples=len(stats),worst=worst,per_seed=stats,all_commanded_starts_and_target_arrays_match=True))
assert len(stats)==100 and worst["max_position_axis_m"]<=1e-6 and worst["max_yaw_rad"]<=1e-6,worst
scope["dump"](out/"COMPARISON.json",dict(phase="B",selected=select["selected"],paired_seeds=seeds,ppo=p["summary"],dvat=d["summary"],historical_20={x["method"]:scope["summaries"](x["rows"][:20]) for x in (p,d)},early_stop={x["method"]:sum(r["steps"]<240 for r in x["rows"]) for x in (p,d)},model_sha256={x["method"]:x["model_sha256"] for x in (p,d)},worst_reset_difference=worst))
