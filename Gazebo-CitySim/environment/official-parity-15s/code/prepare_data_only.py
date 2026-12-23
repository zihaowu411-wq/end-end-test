from pathlib import Path
import ast, hashlib, json, math
from math import sin,cos,hypot
from dataclasses import dataclass
import numpy as np

base=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA/input")
src=base/"citysim-source"
old=base/"citysim-b"
ROOT=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222/scenes")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[src/"urban/boxes.json",src/"city.py",src/"urban_map.py",old/"cityb.py"]+[old/(s+".npz") for s in ("train","val","test")]
before={str(p):sha(p) for p in sources}
assert before[str(src/"urban/boxes.json")]=="a403d4d94b28e2d05d1073e5203b87c32c2bbd87ef09c800c6121a087060ae70"
geo=json.loads((src/"urban/boxes.json").read_text())
@dataclass(frozen=True)
class Pose:
    x:float
    y:float
    yaw:float
    z:float
def getfunc(p,name):
    mod=ast.parse(p.read_text())
    nodes=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1
    return nodes[0]
# Execute only previously archived pure geometry/data routines, never simulator imports or environment classes.
for name in ("near","blocked","envelope"):
    f=getfunc(src/"city.py",name)
    exec(compile(ast.Module(body=[f],type_ignores=[]),str(src/"city.py"),"exec"),globals())
f=getfunc(old/"cityb.py","distance")
exec(compile(ast.Module(body=[f],type_ignores=[]),str(old/"cityb.py"),"exec"),globals())
f=getfunc(old/"cityb.py","build_bank")
source=ast.get_source_segment((old/"cityb.py").read_text(),f)
changes={"730000":"1930000","rng.uniform(.6,.95,4)":"rng.uniform(.6,.95,5)","240":"300","241":"301"}
for a,b in changes.items():
    assert a in source
    source=source.replace(a,b)
ROOT.mkdir(mode=0o700,exist_ok=False)
(ROOT/"source_data_only.py").write_text(source+"\n")
exec(compile(source,str(ROOT/"source_data_only.py"),"exec"),globals())
build_bank()
all_seeds=set()
newpaths=set()
oldpaths=set()
oldseeds=set()
for split in ("train","val","test"):
    with np.load(old/(split+".npz"),allow_pickle=False) as data:
        oldseeds.update(map(int,data["seeds"]))
        oldpaths.update(hashlib.sha256(np.asarray(path).tobytes()).hexdigest() for path in data["poses"])
report={}
boxes=np.asarray([b[:-1] for b in geo if b[2]+b[7]>=1.1],dtype=float)
for split,count in (("train",512),("val",48),("test",100)):
    p=ROOT/(split+".npz")
    with np.load(p,allow_pickle=False) as data:
        poses,starts,clearances,seeds=[data[k] for k in ("poses","starts","clearance","seeds")]
        assert poses.shape==(count,301,4) and starts.shape==(count,4) and clearances.shape==(count,) and seeds.shape==(count,)
        assert all(np.isfinite(arr).all() for arr in [poses,starts,clearances])
        prefix_hashes=[hashlib.sha256(np.asarray(path[:241]).tobytes()).hexdigest() for path in poses]
        full_hashes=[hashlib.sha256(np.asarray(path).tobytes()).hexdigest() for path in poses]
        segmentmax=float(np.linalg.norm(np.diff(poses[:,:,[0,1]],axis=1),axis=2).max())
        mins=[]
        for path,start,c in zip(poses,starts,clearances):
            assert max(abs(path[:,:2]).ravel())<=49.5 and max(abs(start[:2]))<=49.5
            assert not blocked(Pose(*start),Pose(*path[0]))
            assert not any(envelope(Pose(*q)) for q in path)
            ref=path[:,:2]-2*np.column_stack([np.cos(path[:,2]),np.sin(path[:,2])])
            fresh=distance(np.concatenate([path[:,:2],ref]),boxes)
            assert fresh>=1.35 and np.isclose(fresh,c,rtol=1e-11,atol=1e-11)
            mins.append(fresh)
        assert len(set(full_hashes))==count and not newpaths.intersection(full_hashes)
        assert not set(prefix_hashes).intersection(oldpaths)
        assert len(set(map(int,seeds)))==count and not all_seeds.intersection(map(int,seeds)) and not oldseeds.intersection(map(int,seeds))
        all_seeds.update(map(int,seeds));newpaths.update(full_hashes)
        report[split]={"count":count,"pose_shape":list(poses.shape),"sample_interval_s":0.05,"elapsed_duration_s":15.0,"minimum_archived_geometric_clearance_m":min(mins),"maximum_between_samples_horizontal_displacement_m":segmentmax,"starts_blocked":0,"sampled_target_geometry_intersections":0,"sha256":sha(p)}
after={str(p):sha(p) for p in sources}
assert after==before
manifest={"status":"STATIC_DATA_ONLY_VERIFIED","source_hashes_before_after_equal":True,"source_sha256":before,"data":report,"scene_logic":"Existing B archived geometry/data functions only; 300 intervals/301 samples; new seeds; otherwise same archived settings.","disjoint_new_seed_and_full_record_hashes":len(all_seeds)==660 and len(newpaths)==660,"old_prefix_and_seed_hash_overlap":False,"limitations":"Pure synthetic passive scene data only. Static geometry at sampled positions, initial visibility and existing planar clearance; not actual vehicle control, flight, trajectory tracking performance, continuous-time collision proof, or simulator preflight. No model, control, algorithm, reward or simulation executed."}
(ROOT/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"status":manifest["status"],"data":report,"manifest_sha256":sha(ROOT/"MANIFEST.json")}),flush=True)
