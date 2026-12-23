from pathlib import Path
import ast,hashlib,json,math
from math import sin,cos,hypot
from dataclasses import dataclass
from collections import Counter
import numpy as np
base=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA/input");src=base/"citysim-source";old=base/"citysim-b"
run=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222")
preview=run/"scenes-diverse-v4-40s-global";out=preview/"bank"
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
sources=[src/"urban/boxes.json",src/"city.py",src/"urban_map.py",old/"cityb.py",preview/"preview-four.npz",preview/"PREVIEW_MANIFEST.json"]
for folder in (old,run/"scenes",run/"scenes-diverse-v2",run/"scenes-diverse-v3"):
    sources += [folder/(s+".npz") for s in ("train","val","test")]
before={str(p):sha(p) for p in sources}
assert before[str(src/"urban/boxes.json")]=="a403d4d94b28e2d05d1073e5203b87c32c2bbd87ef09c800c6121a087060ae70"
assert before[str(preview/"preview-four.npz")]=="4e08c9d5711b74e068319a72fd325896de866c4687814fd0161c87cdb52e16ee"
geo=json.loads((src/"urban/boxes.json").read_text())
@dataclass(frozen=True)
class Pose:
    x:float; y:float; yaw:float; z:float
def get(p,name):
    nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name];assert len(nodes)==1
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),globals())
for name in ("near","blocked","envelope"):get(src/"city.py",name)
get(old/"cityb.py","distance");get(run/"prepare_diverse_data_v4_40s.py","static_check")
boxes=np.asarray([b[:-1] for b in geo if b[2]+b[7]>=1.1],dtype=float)
out.mkdir(mode=0o700,exist_ok=False)
nstep=800;dt=.05;tt=np.arange(801)*dt
hs=("straight","small_turn","large_turn","smooth_curve");ss=("constant","variable");zs=("level","rise","descend","sinusoid")
modes=[(h,s,z) for h in hs for s in ss for z in zs];centers=[(-23.5,0),(0,23.5),(0,-23.5),(23.5,0),(-23.5,-23.5),(-23.5,23.5),(23.5,-23.5),(23.5,23.5),(0,0)]
oldseeds=set();oldh={241:set(),301:set(),801:set()}
for folder in (old,run/"scenes",run/"scenes-diverse-v2",run/"scenes-diverse-v3"):
    for split in ("train","val","test"):
        with np.load(folder/(split+".npz"),allow_pickle=False) as d:
            oldseeds.update(map(int,d["seeds"]))
            for p in d["poses"]:oldh[len(p)].add(hashlib.sha256(p.tobytes()).hexdigest())
with np.load(preview/"preview-four.npz",allow_pickle=False) as d:
    oldseeds.update(map(int,d["seeds"]));oldh[801].update(hashlib.sha256(p.tobytes()).hexdigest() for p in d["poses"])
see=set();seen=set();report={}
for n,(split,count) in enumerate((("train",512),("val",48),("test",100))):
    poses=[];starts=[];clears=[];seeds=[];sites=[];labels=[];attempts=[];mode_counts=Counter();region_counts=Counter()
    order=np.random.default_rng(2800000+n).permutation(len(modes))
    for j in range(count):
        hm,sm,zm=modes[order[j%32]];seed=2830000+n*10000+j
        assert seed not in oldseeds and seed not in seen
        r=np.random.default_rng(seed)
        for trial in range(5000):
            speeds=np.full(nstep,r.uniform(.6,.95)) if sm=="constant" else np.repeat(r.uniform(.6,.95,14),60)[:nstep]
            yaw0=r.uniform(-math.pi,math.pi)
            if hm=="straight":a=np.full(801,yaw0);anchor=400
            else:
                duration=r.uniform(3,8) if hm=="large_turn" else r.uniform(3,10);onset=r.uniform(0,40-duration)
                u=np.clip((tt-onset)/duration,0,1)
                if hm=="small_turn":a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(20,40))*(3*u*u-2*u*u*u)
                elif hm=="large_turn":a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(60,100))*(3*u*u-2*u*u*u)
                else:a=yaw0+r.choice((-1,1))*np.deg2rad(r.uniform(20,100))*.5*(1-np.cos(2*math.pi*u))
                anchor=int(round((onset+duration/2)/dt))
            mid=(a[:-1]+a[1:])/2;scale=np.sinc(np.diff(a)/(2*math.pi))
            xy=np.column_stack([np.r_[0,np.cumsum(np.cos(mid)*speeds*dt*scale)],np.r_[0,np.cumsum(np.sin(mid)*speeds*dt*scale)]])
            ref=xy-2*np.column_stack([np.cos(a),np.sin(a)])
            # Primary anchor cycles across all nine archived street centers.
            # Candidate fallback may use another center; report actual coverage.
            site=centers[(j+trial//100)%len(centers)]
            shift=np.asarray(site)+r.uniform(-1.5,1.5,2)-xy[anchor]
            xp=xy+shift;rp=ref+shift
            sparse=np.concatenate([xp[::20],rp[::20],xp[-1:],rp[-1:]])
            if max(abs(sparse).ravel())>49.5 or distance(sparse,boxes)<1.35:continue
            if zm=="level":z=np.full(801,3.0)
            elif zm=="rise":z=3+r.uniform(.9,1.1)*tt/40
            elif zm=="descend":z=3-r.uniform(.9,1.1)*tt/40
            else:z=3+r.choice((-1,1))*r.uniform(.9,1.1)*np.sin(2*math.pi*tt/r.uniform(10,14))
            path=np.column_stack([xp,a,z]);start=(*rp[0],a[0]+r.uniform(-.10,.10),3.)
            clearance=static_check(path,start,rp)
            if clearance is None:continue
            hh=hashlib.sha256(path.tobytes()).hexdigest()
            assert hh not in see and hh not in oldh[801] and all(hashlib.sha256(path[:k].tobytes()).hexdigest() not in oldh[k] for k in (241,301))
            seen.add(seed);see.add(hh);poses.append(path);starts.append(start);clears.append(clearance);seeds.append(seed);labels.append((hm,sm,zm));sites.append(site);attempts.append(trial+1);mode_counts["/".join((hm,sm,zm))]+=1;region_counts[str(site)]+=1
            if (j+1)%32==0:print(split,j+1,count,"last_attempts",trial+1,flush=True)
            break
        else:
            print("FAILED",split,j,hm,sm,zm,flush=True)
            if poses:np.savez_compressed(out/(split+"-PARTIAL.npz"),poses=poses,starts=starts,clearance=clears,seeds=seeds,modes=labels,sector_centers=sites)
            raise RuntimeError((split,j,hm,sm,zm))
    p=out/(split+".npz");np.savez_compressed(p,poses=poses,starts=starts,clearance=clears,seeds=seeds,modes=labels,sector_centers=sites)
    with np.load(p,allow_pickle=False) as d:assert d["poses"].shape==(count,801,4) and np.isfinite(d["poses"]).all() and len(mode_counts)==32
    report[split]={"count":count,"shape":[count,801,4],"duration_s":40,"sample_interval_s":dt,"minimum_static_clearance":min(clears),"modes":dict(mode_counts),"region_centers":dict(region_counts),"maximum_attempts":max(attempts),"sha256":sha(p)}
    print(split,"finished",count,min(clears),flush=True)
assert len(see)==len(seen)==660 and before=={str(p):sha(p) for p in sources}
manifest={"status":"STATIC_DATA_ONLY_VERIFIED","files":report,"historical_hashes":before,"historical_hashes_unchanged":True,"record_and_seed_overlap":False,"mode_combinations":32,"regions":"Static anchors distributed over the city; actual counts recorded. Training validation test trajectories and seeds are independent, but may cross the same urban areas; geography is not held out.","scope":"Passive synthetic scene records only. Sample points and adjacent midpoints geometry checks, old clearance and boundary; no continuous physical collision guarantee, actual flight, simulator or tracking execution. Preview records excluded."}
(out/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"status":manifest["status"],"files":{s:{k:v for k,v in d.items() if k!="modes"} for s,d in report.items()},"manifest_sha256":sha(out/"MANIFEST.json")}),flush=True)
