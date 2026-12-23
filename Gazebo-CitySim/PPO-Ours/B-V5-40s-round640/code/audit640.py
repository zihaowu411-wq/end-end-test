from pathlib import Path as P
import hashlib,json,math,statistics as st,csv,zipfile
from collections import Counter
import numpy as np
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def read(p):return json.loads(P(p).read_text(encoding="utf-8"))
S=P("results");T=S/"transfer";D=S/"val-0640"
r=read(D/"report.json"); final=T/"final.zip"
weight=sha(final); bank=sha("v5/scenes/val.npz")
assert weight==sha(S/"round-0640.zip")==r["model_sha256"]==read(T/"status.json")["sha256"]
assert bank==r["bank_sha256"]==read("v5/scenes/MANIFEST.json")["files"]["val"]["sha256"]
assert r["split"]=="val" and r["count"]==len(r["rows"])==128 and r["planned_frames"]==800 and r["required_frames"]==760
with zipfile.ZipFile(final) as z:
 assert z.testzip() is None and json.loads(z.read("data"))["num_timesteps"]==640*2048
it=[json.loads(x) for x in (T/"iterations.jsonl").read_text().splitlines()]
assert [x["round"] for x in it]==list(range(513,641))
cams=sorted(D.glob("sim-*/v5-camera.json"));assert len(cams)>=8
for c in cams:
 v=read(c)
 assert v["split"]=="val" and v["bank_sha256"]==bank and (v["width"],v["height"],v["steps"],v["hz"])==(256,144,800,20) and abs(v["hfov_deg"]-70)<.001
names=dict(straight="直线",small_turn="小幅转向",large_turn="大幅转向",smooth_curve="平滑曲线",multi_turn="连续转弯",s_curve="S形",level="等高",rise="爬升",descend="下降",sinusoid="正弦升降",constant="匀速",variable="变速")
rows=r["rows"];path_ids=set();seed_ids=set(); data=[]
with np.load("v5/scenes/val.npz",allow_pickle=False) as d:
 assert d["poses"].shape==(128,801,4)
 for i,x in enumerate(rows):
  assert x==read(D/f"episode-{i:03d}.json") and x["round"]==640 and x["model_sha256"]==weight and x["bank_sha256"]==bank
  a,b=d["starts"][i],d["poses"][i]
  h=hashlib.sha256(np.ascontiguousarray(np.r_[a,b.ravel()],dtype="<f8").tobytes()).hexdigest()
  assert x["scenario_sha256"]==h and x["route_id"]==i and x["route_seed"]==d["seeds"][i] and x["route_mode"]=="/".join(d["modes"][i].tolist())
  path_ids.add(h);seed_ids.add(x["route_seed"])
  mode=x["route_mode"].split("/")
  assert (np.ptp(b[:,3])==0)==(mode[2]=="level")
  v=round(800*x["visible"]);e=round(800*x["etr"])
  assert 0<=e<=v<=x["steps"]<=800 and e/800==x["etr"] and v/800==x["visible"]
  safe=x["steps"]==800 and not any(x[k] for k in ("collision","boundary","distance_event","early_stop"))
  assert x["safe_complete"]==safe and x["success"]==(safe and e>=760)
  data.append([i,x["route_seed"],*[names[m] for m in mode],int(x["success"]),int(safe),x["steps"],e,v,e-760,round(100*x["etr"],4),round(100*x["visible"],4),round(x["gap_mae_m"],6),round(x["altitude_mae_m"],6),int(x["collision"]),int(x["boundary"]),h])
assert len(path_ids)==len(seed_ids)==128 and len(set(x["route_mode"] for x in rows))==48
for k,v in r["summary"].items():assert math.isclose(v,st.mean(x[k] for x in rows),abs_tol=1e-11)
assert r["passed"]==sum(x["success"] for x in rows)
print("frame counts",Counter(x[8] for x in data),sum(x[8] for x in data),sum(x[9] for x in data))
print("failure",[x[:15] for x in data if not x[5]])
for group in ["multi_turn","s_curve","level","3D"]:
 q=[x for x in rows if (not x["route_mode"].endswith("level") if group=="3D" else group in x["route_mode"].split("/"))]
 print(group,len(q),sum(x["success"] for x in q),100*st.mean(x["etr"] for x in q))
out=S/"V5-0640-val.csv"
with out.open("w",encoding="utf-8-sig",newline="") as f:
 w=csv.writer(f)
 w.writerow(["路线编号","随机种子","水平运动","速度模式","高度模式","成功","安全完成","实际步数","有效帧数","可见帧数","超过760帧的帧数","有效跟踪率(%)","可见率(%)","距离MAE(m)","高度MAE(m)","碰撞","越界","场景SHA256"])
 w.writerows(data)
files=[P(p) for p in ["v5ppo.py","train40.py","validate40.py","score40.py","select40.py","after128.py","audit640.py","env.sh","prepare.sh","v5/scenes/val.npz","v5/scenes/MANIFEST.json","logs/after128.log","logs/train.log","logs/code.sha256","logs/setup.log","logs/train.exit","logs/after128.exit"]]
files+=[S/p for p in ["round-0640.json","banks.json","evaluation-plan.json","final-val-0640.json"]]
files+=[T/p for p in ["status.json","config.json","initialization.json","episodes.jsonl","iterations.jsonl","final.zip"]]
files+=[D/"report.json",out]+sorted(D.glob("episode-*.json"))+cams
pack=S/"CitySim-V5-0640-validation.zip"
with zipfile.ZipFile(pack,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in files:z.write(p,p.as_posix())
 z.writestr("SHA256SUMS","".join(sha(p)+"  "+p.as_posix()+"\n" for p in files))
print("archived",len(files))
print("CSV",sha(out))
print("ZIP",sha(pack))
