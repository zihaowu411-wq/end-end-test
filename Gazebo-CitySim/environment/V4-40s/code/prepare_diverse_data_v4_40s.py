from pathlib import Path
import ast, hashlib, json, math
from math import sin,cos,hypot
from dataclasses import dataclass
from collections import Counter
import numpy as np
base=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA/input")
src=base/"citysim-source"; old=base/"citysim-b"
run=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222")
prev=run/"scenes"; v2=run/"scenes-diverse-v2"; v3=run/"scenes-diverse-v3"; out=run/"scenes-diverse-v4-40s"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[src/"urban/boxes.json",src/"city.py",src/"urban_map.py",old/"cityb.py"]+[old/(s+".npz") for s in ("train","val","test")]+[prev/(s+".npz") for s in ("train","val","test")]+[prev/"MANIFEST.json"]+[v2/(t+".npz") for t in ("train","val","test")]+[v2/"MANIFEST.json"]+[v3/(t+".npz") for t in ("train","val","test")]+[v3/"MANIFEST.json"]
before={str(p):sha(p) for p in sources}
assert before[str(src/"urban/boxes.json")]=="a403d4d94b28e2d05d1073e5203b87c32c2bbd87ef09c800c6121a087060ae70"
geo=json.loads((src/"urban/boxes.json").read_text())
@dataclass(frozen=True)
class Pose:
    x:float; y:float; yaw:float; z:float
def use_func(p,name):
    nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name]; assert len(nodes)==1
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),globals())
for name in ("near","blocked","envelope"): use_func(src/"city.py",name)
use_func(old/"cityb.py","distance")
boxes=np.asarray([b[:-1] for b in geo if b[2]+b[7]>=1.1],dtype=float)
centers={"train":[(0,-23.5),(-23.5,0),(23.5,0),(0,23.5)],"val":[(-23.5,-23.5),(23.5,23.5)],"test":[(-23.5,23.5),(23.5,-23.5),(0,0)]}
out.mkdir(mode=0o700,exist_ok=False)
nstep=800; dt=.05; tt=np.arange(801)*dt
h_modes=("straight","small_turn","large_turn","smooth_curve")
s_modes=("constant","variable")
z_modes=("level","rise","descend","sinusoid")
modes=[(h,s,z) for h in h_modes for s in s_modes for z in z_modes]
all_seeds=set(); hashes=set(); prior_seeds=set(); prior_full=set(); prior_prefix=set()
for folder in (old,prev,v2,v3):
    for split in ("train","val","test"):
        with np.load(folder/(split+".npz"),allow_pickle=False) as d:
            prior_seeds.update(map(int,d["seeds"]))
            for p in d["poses"]:
                hh=hashlib.sha256(np.asarray(p).tobytes()).hexdigest()
                if len(p)==241: prior_prefix.add(hh)
                else: prior_full.add(hh)
def static_check(path,start,ref):
    xy=path[:,:2]
    samples=np.concatenate([xy,(xy[:-1]+xy[1:])/2,ref,(ref[:-1]+ref[1:])/2])
    c=distance(samples,boxes)
    if c<1.35 or max(abs(samples).ravel())>49.5 or blocked(Pose(*start),Pose(*path[0])):return None
    mids=(path[:-1]+path[1:])/2
    if any(envelope(Pose(*q)) for q in np.concatenate([path,mids])):return None
    return c
report={}
for n,split in enumerate(("train","val","test")):
    count={"train":512,"val":48,"test":100}[split]
    poses=[]; starts=[]; clears=[]; seeds=[]; labels=[]; used_sites=[]; mode_counts=Counter()
    order=np.random.default_rng(2600000+n).permutation(len(modes))
    for i in range(count):
        seed=2630000+n*10000+i
        assert seed not in all_seeds and seed not in prior_seeds
        r=np.random.default_rng(seed)
        hm,sm,zm=modes[order[i%len(modes)]]
        for attempt in range(3500):
            speeds=np.full(nstep,r.uniform(.6,.95)) if sm=="constant" else np.repeat(r.uniform(.6,.95,14),60)[:nstep]
            yaw0=r.uniform(-math.pi,math.pi)
            if hm=="straight": a=np.full(801,yaw0)
            else:
                duration=r.uniform(3,8) if hm=="large_turn" else r.uniform(3,10)
                onset=r.uniform(0,40-duration)
                u=np.clip((tt-onset)/duration,0,1)
                if hm=="small_turn": a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(20,40))*(3*u*u-2*u*u*u)
                elif hm=="large_turn": a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(60,100))*(3*u*u-2*u*u*u)
                else: a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(20,100))*.5*(1-np.cos(2*math.pi*u))
            mid=(a[:-1]+a[1:])/2; scale=np.sinc(np.diff(a)/(2*math.pi))
            xy=np.column_stack([np.r_[0,np.cumsum(np.cos(mid)*speeds*dt*scale)],np.r_[0,np.cumsum(np.sin(mid)*speeds*dt*scale)]])
            ref=xy-2*np.column_stack([np.cos(a),np.sin(a)])
            u=np.concatenate([xy,ref]); sites=centers[split]; site=sites[i%len(sites)]
            loc=np.asarray(site)+r.uniform(-5,5,2); shift=loc-(u.max(0)+u.min(0))/2; points=u+shift
            if zm=="level":z=np.full(801,3.0)
            elif zm=="rise":z=3+r.uniform(.9,1.1)*tt/40
            elif zm=="descend":z=3-r.uniform(.9,1.1)*tt/40
            else:z=3+r.choice((-1,1))*r.uniform(.9,1.1)*np.sin(2*math.pi*tt/r.uniform(10,14))
            path=np.column_stack([points[:801],a,z]); start=(*points[801],a[0]+r.uniform(-.10,.10),3.)
            c=static_check(path,start,points[801:])
            if c is None:continue
            hh=hashlib.sha256(path.tobytes()).hexdigest(); hold=hashlib.sha256(path[:241].tobytes()).hexdigest()
            assert hh not in hashes and hh not in prior_full and hold not in prior_prefix and hashlib.sha256(path[:301].tobytes()).hexdigest() not in prior_full
            hashes.add(hh); all_seeds.add(seed);poses.append(path);starts.append(start);clears.append(c);seeds.append(seed);labels.append((hm,sm,zm));used_sites.append(site);mode_counts["/".join((hm,sm,zm))]+=1
            if (i+1)%64==0:print(split,"progress",i+1,"/",count,flush=True)
            break
        else:raise RuntimeError((split,i,hm,sm,zm))
    p=out/(split+".npz"); np.savez_compressed(p,poses=poses,starts=starts,clearance=clears,seeds=seeds,modes=labels,sector_centers=used_sites)
    with np.load(p,allow_pickle=False) as d:
        assert d["poses"].shape==(count,801,4) and np.isfinite(d["poses"]).all()
        assert d["seeds"].shape==(count,) and len(mode_counts)==32
    report[split]={"count":count,"shape":[count,801,4],"duration_s":40,"sample_interval_s":dt,"minimum_static_clearance":min(clears),"modes":dict(sorted(mode_counts.items())),"sha256":sha(p)}
    print(split,count, min(clears),flush=True)
assert len(hashes)==len(all_seeds)==660 and before=={str(p):sha(p) for p in sources}
manifest={"status":"STATIC_DATA_ONLY_VERIFIED","files":report,"historical_hashes":before,"historical_hashes_unchanged":True,"record_and_seed_overlap":False,"mode_combinations":32,"geographic_note":"Longer 40s records may cross original local district envelopes; record and seed isolation is confirmed, geographic non-overlap is not claimed.","scope":"Passive synthetic recorded cooperative scene data only. Static geometry checked at samples and adjacent segment midpoints. This does not prove continuous collision safety, actual flight, simulator execution or performance of any strategy."}
(out/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"status":manifest["status"],"files":{s:{k:v for k,v in d.items() if k!="modes"} for s,d in report.items()},"manifest_sha256":sha(out/"MANIFEST.json")}),flush=True)
