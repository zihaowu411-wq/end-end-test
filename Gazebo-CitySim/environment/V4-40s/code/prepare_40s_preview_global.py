from pathlib import Path
import ast,hashlib,json,math
from math import sin,cos,hypot
from dataclasses import dataclass
import numpy as np
base=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA/input"); src=base/"citysim-source"; old=base/"citysim-b"
run=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222")
out=run/"scenes-diverse-v4-40s-global"
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
sources=[src/"urban/boxes.json",src/"city.py",src/"urban_map.py",old/"cityb.py"]
for folder in (old,run/"scenes",run/"scenes-diverse-v2",run/"scenes-diverse-v3"):
    sources += [folder/(s+".npz") for s in ("train","val","test")]
before={str(p):sha(p) for p in sources}
assert before[str(src/"urban/boxes.json")]=="a403d4d94b28e2d05d1073e5203b87c32c2bbd87ef09c800c6121a087060ae70"
geo=json.loads((src/"urban/boxes.json").read_text())
@dataclass(frozen=True)
class Pose:
    x:float; y:float; yaw:float; z:float
def get(p,name):
    nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name];assert len(nodes)==1
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),globals())
for name in ("near","blocked","envelope"):get(src/"city.py",name)
get(old/"cityb.py","distance")
get(run/"prepare_diverse_data_v4_40s.py","static_check")
boxes=np.asarray([b[:-1] for b in geo if b[2]+b[7]>=1.1],dtype=float)
out.mkdir(mode=0o700,exist_ok=False)
nstep=800; dt=.05; tt=np.arange(801)*dt
modes=[("straight","constant","level"),("small_turn","variable","descend"),("large_turn","constant","sinusoid"),("smooth_curve","constant","level")]
# Separate four-way static preview: ordered districts; not a training/validation/test bank.
candidate_centers=[(-23.5,0),(0,23.5),(0,-23.5),(23.5,0),(-23.5,-23.5),(-23.5,23.5),(23.5,-23.5),(23.5,23.5),(0,0)]
poses=[];starts=[];clears=[];seeds=[];sites=[];labels=[];attempts=[]
for j,(hm,sm,zm) in enumerate(modes):
    seed=2730000+j;r=np.random.default_rng(seed)
    for trial in range(5000):
        speeds=np.full(nstep,r.uniform(.6,.95)) if sm=="constant" else np.repeat(r.uniform(.6,.95,14),60)[:nstep]
        yaw0=r.uniform(-math.pi,math.pi)
        if hm=="straight":
            a=np.full(801,yaw0); anchor=400
        else:
            duration=r.uniform(3,8) if hm=="large_turn" else r.uniform(3,10)
            onset=r.uniform(0,40-duration)
            u=np.clip((tt-onset)/duration,0,1)
            if hm=="small_turn": a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(20,40))*(3*u*u-2*u*u*u)
            elif hm=="large_turn": a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(60,100))*(3*u*u-2*u*u*u)
            else: a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(20,100))*.5*(1-np.cos(2*math.pi*u))
            anchor=int(round((onset+duration/2)/dt))
        mid=(a[:-1]+a[1:])/2;scale=np.sinc(np.diff(a)/(2*math.pi))
        xy=np.column_stack([np.r_[0,np.cumsum(np.cos(mid)*speeds*dt*scale)],np.r_[0,np.cumsum(np.sin(mid)*speeds*dt*scale)]])
        ref=xy-2*np.column_stack([np.cos(a),np.sin(a)])
        site=candidate_centers[(trial+j)%len(candidate_centers)]
        shift=np.asarray(site)+r.uniform(-1.5,1.5,2)-xy[anchor]
        xp=xy+shift; rp=ref+shift
        sparse=np.concatenate([xp[::20],rp[::20],xp[-1:],rp[-1:]])
        if max(abs(sparse).ravel())>49.5 or distance(sparse,boxes)<1.35:continue
        if zm=="level":z=np.full(801,3.0)
        elif zm=="rise":z=3+r.uniform(.9,1.1)*tt/40
        elif zm=="descend":z=3-r.uniform(.9,1.1)*tt/40
        else:z=3+r.choice((-1,1))*r.uniform(.9,1.1)*np.sin(2*math.pi*tt/r.uniform(10,14))
        path=np.column_stack([xp,a,z]); start=(*rp[0],a[0]+r.uniform(-.10,.10),3.)
        clearance=static_check(path,start,rp)
        if clearance is None:continue
        poses.append(path);starts.append(start);clears.append(clearance);seeds.append(seed);sites.append(site);labels.append((hm,sm,zm));attempts.append(trial+1)
        print("preview accepted",hm,trial+1,clearance,flush=True)
        break
    else:
        print("FAILED",hm,"5000",flush=True);break
    # Preserve completed examples even if a later category cannot be verified.
    np.savez_compressed(out/("preview-"+hm+".npz"),poses=[poses[-1]],starts=[starts[-1]],clearance=[clears[-1]],seeds=[seeds[-1]],modes=[labels[-1]],sector_centers=[sites[-1]])
assert before=={str(p):sha(p) for p in sources}
if len(poses)!=4:raise RuntimeError("Not all four mode previews passed")
p=out/"preview-four.npz";np.savez_compressed(p,poses=poses,starts=starts,clearance=clears,seeds=seeds,modes=labels,sector_centers=sites)
with np.load(p,allow_pickle=False) as q:assert q["poses"].shape==(4,801,4) and np.isfinite(q["poses"]).all()
doc={"status":"FOUR_STATIC_PREVIEWS_VERIFIED","duration_s":40,"sample_interval_s":.05,"count":4,"source_hashes_unchanged":True,"records":[{"index":i,"seed":int(seeds[i]),"mode":labels[i],"center":sites[i],"minimum_clearance":clears[i],"attempts":attempts[i]} for i in range(4)],"sha256":sha(p),"scope":"Static-only previews, not a completed train/validation/test bank. Sample and midpoint checks only; no physical collision guarantee or simulator or tracking execution."}
(out/"PREVIEW_MANIFEST.json").write_text(json.dumps(doc,indent=2)+"\n");print(json.dumps(doc),flush=True)
