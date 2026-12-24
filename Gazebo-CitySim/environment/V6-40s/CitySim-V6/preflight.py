"""Check vectorized inference without training or optimizer updates."""
from functools import partial
from pathlib import Path
import argparse,os,json
import numpy as np
from v6 import train_factory,digest,REWARD_ID

def preflight(out):
    import torch
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    parent=Path(os.environ["CITYSIM_ROOT"])/"checkpoints/B-640.zip"
    checkpoint=digest(parent)
    assert checkpoint==json.loads(parent.with_suffix(".json").read_text())["sha256"]
    v=SubprocVecEnv([partial(train_factory,out,i) for i in range(2)],start_method="spawn")
    try:
        model=RecurrentPPO.load(parent,env=v,device="cuda",force_reset=True,seed=17,n_steps=256)
        v.seed(17)
        v.set_options([{"route_id":0},{"route_id":16}])
        obs=v.reset()
        assert obs.shape==(2,3,144,256) and obs.dtype==np.uint8
        assert v.get_attr("duration")==[800,800] and v.get_attr("split")==["train","train"]
        state=None
        for j in range(12):
            a,state=model.predict(obs,state=state,episode_start=np.asarray([j==0]*2),deterministic=True)
            obs,r,done,inf=v.step(a)
            assert not any(done) and np.isfinite(r).all() and np.isfinite(a).all()
            assert np.allclose(r,[x["unshaped_reward"]+x["transverse_shaping_reward"] for x in inf])
            assert all(x["reward_id"]==REWARD_ID and x["episode_duration_steps"]==800 for x in inf)
        assert set(x["route_mode"].split("_")[0] for x in inf)=={"corner","building"}
        result=dict(objects=[x["focus_name"] for x in inf],model=checkpoint,train_routes=[x["route_id"] for x in inf],obs=list(obs.shape),
                    actions=list(a.shape),steps_per_worker=j+1)
        print("Train workers PASS",result)
    finally:
        v.close()
    assert digest(parent)==checkpoint
    (out/"workers.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    preflight(p.parse_args().out)
