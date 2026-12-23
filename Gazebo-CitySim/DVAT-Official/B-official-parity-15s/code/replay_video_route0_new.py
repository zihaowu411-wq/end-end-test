import hashlib,json,subprocess
from pathlib import Path
import numpy as np
import torch
import evaluate_frozen_parity as ev
root=ev.ROOT
assert (root/"PAPER12_FINISHED").is_file()
out=root/"video-route0-new"
out.mkdir(exist_ok=False)
model=root/"formal/step-0001048560/actor.pt"
meta=json.loads((root/"eval12-final/SUMMARY.json").read_text())
assert ev.digest(model)==meta["model_sha256"]
bank=ev.BASE/"input/citysim-b"
assert ev.digest(bank/"test.npz")==meta["protocol"]["bank_sha256"]
ev.cityb.ROOT=bank
torch.set_num_threads(1)
env=ev.FrozenVisualParityEval(ev.S.parent/"one_pillar.sdf",out/"sim",stage="B",rtf=30,tracking_reward="safe-effective-tracking",target_gap_m=2.,camera_resolution=(224,224),split="test")
ff=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-f","rawvideo","-pixel_format","rgb24","-video_size","224x224","-framerate","20","-i","-","-vf","scale=672:672:flags=neighbor","-c:v","libx264","-pix_fmt","yuv420p","-crf","17","-movflags","+faststart",str(out/"D-VAT-CitySim-B-route0.mp4")],stdin=subprocess.PIPE)
count=0
orig=env.step
def capture(action):
    global count
    res=orig(action)
    frame=np.ascontiguousarray(env.front_frame,dtype=np.uint8)
    assert frame.shape==(224,224,3)
    ff.stdin.write(frame.tobytes())
    count+=1
    return res
try:
    env.step=capture
    policy=ev.load_actor(model,env,"cuda")
    row=ev.trial(env,policy,"dvat",0)
finally:
    ff.stdin.close()
    rc=ff.wait()
    env.close()
assert rc==0 and count==row["steps"]
previous=json.loads((root/"eval12-final/episodes/episodes.jsonl").read_text().splitlines()[0])
assert row["scenario_sha256"]==previous["scenario_sha256"]
record={"model_sha256":ev.digest(model),"replay":row,"original":previous,"video_frames":count,"camera":"224x224 RGB source nearest-neighbor 672x672"}
(out/"REPLAY.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
