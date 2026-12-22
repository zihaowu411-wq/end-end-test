from cityb import make,ROOT
import json
from PIL import Image
import numpy as np
r={}
for method in ("ppo","dvat"):
    env=make(method,ROOT/("smoke-"+method),split="test")
    try:
        obs,info=env.reset(seed=17,options={"route_id":0})
        Image.fromarray(env.front_frame).save(ROOT/(method+"-city-frame.png"))
        img=obs["rgb"] if method=="dvat" else obs
        assert env.front_frame.shape==(144,256,3) and env.front_frame.std()>3
        assert img.shape==((3,3,144,256) if method=="dvat" else (3,144,256)),img.shape
        row=[]
        for i in range(8):
            before=env.image_stamp
            cmd=np.zeros(4,np.float32)
            obs,rew,done,trunc,info=env.step(cmd)
            assert env.image_stamp>before
            row.append([info[k] for k in ("target_x","target_y","target_z")])
            if done or trunc: break
        r[method]=row
    finally:
        env.close()
assert len(r["ppo"])==len(r["dvat"])==8,r
assert np.allclose(r["ppo"],r["dvat"],atol=1e-6,rtol=0)
(ROOT/"SMOKE_PASSED.json").write_text(json.dumps(r))
print("smoke passed")
