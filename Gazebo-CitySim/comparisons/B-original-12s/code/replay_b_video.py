import json,hashlib,subprocess
from pathlib import Path
import numpy as np
from evaluate_cityb import trial,make,ROOT,load_actor,RecurrentPPO
out=ROOT/"replay-b-paired-route0"
out.mkdir(exist_ok=False)
report=json.loads((ROOT/"eval-formal/COMPARISON.json").read_text())
summary={}
i=0
for kind in ("ppo","dvat"):
    model=Path(report["models"][kind]["model"])
    assert hashlib.sha256(model.read_bytes()).hexdigest()==report["models"][kind]["sha256"]
    e=make(kind,out/(kind+"-sim"),"test")
    f=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-f","rawvideo","-pixel_format","rgb24","-video_size","256x144","-framerate","20","-i","-","-vf","scale=768:432:flags=neighbor","-c:v","libx264","-pix_fmt","yuv420p","-crf","17","-movflags","+faststart",str(out/(kind+"-B-route0.mp4"))],stdin=subprocess.PIPE)
    n=[0]
    old=e.step
    def capture(action):
        result=old(action)
        frame=np.ascontiguousarray(e.front_frame,dtype=np.uint8)
        assert frame.shape==(144,256,3)
        f.stdin.write(frame.tobytes())
        n[0]+=1
        return result
    try:
        e.step=capture
        policy=load_actor(model,e,"cuda") if kind=="dvat" else RecurrentPPO.load(model,device="cuda")
        row=trial(e,policy,kind,i)
        assert n[0]==row["steps"]
        summary[kind]={"replay":row,"original":json.loads((ROOT/"eval-formal"/kind/"episodes.jsonl").read_text().splitlines()[i]),"frames":n[0],"model_sha256":report["models"][kind]["sha256"]}
        print(kind,n[0],row,flush=True)
    finally:
        f.stdin.close()
        rc=f.wait()
        e.close()
    assert rc==0
(out/"REPLAY.json").write_text(json.dumps(summary,indent=2))
print("REPLAY COMPLETE",flush=True)
