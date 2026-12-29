"""Extract conservative, altitude-dependent visual bounds from CitySim's actual meshes.
Requires V5/tools/triangles.cpp compiled against gz-common5-graphics.
"""
import os,subprocess,json
from pathlib import Path
import numpy as np
from urban_map import link
from v6 import digest,ROOT
def bake():
    tool=ROOT/"scratch/triangles"
    if not tool.exists():
        tool.parent.mkdir(exist_ok=True)
        flags=subprocess.check_output(["pkg-config","--cflags","--libs","gz-common5-graphics"],text=True)
        subprocess.run(["g++","-O2",os.environ["V5"]+"/tools/triangles.cpp","-o",str(tool),*flags.split()],check=True)
    cache={}
    table={}
    for c in link.findall("collision"):
        name=c.get("name")
        kind,_,id=name.rpartition("_")
        if kind not in ("thrift_shop","salon","law_office"):continue
        v=link.find(f"visual[@name='{kind}{id}']")
        pos=np.fromstring(v.findtext("pose"),sep=" ")
        s=np.fromstring(v.findtext("geometry/mesh/scale"),sep=" ")
        mesh=v.findtext("geometry/mesh/uri").removeprefix("file://")
        if mesh not in cache:
            cache[mesh]=np.frombuffer(subprocess.check_output([str(tool),mesh]),np.float64).reshape(-1,3,3)
        a,b=np.cos(pos[-1]),np.sin(pos[-1])
        xyz=cache[mesh]*s@np.array([[a,b,0.],[-b,a,0.],[0,0,1.]])+pos[:3]
        bot=xyz[:,:,2].min(1)
        top=xyz[:,:,2].max(1)
        def bounds(z,half):
            p=xyz[(bot<=z+half)&(top>=z-half),:,:2]
            return np.r_[p.min((0,1))-1e-5,p.max((0,1))+1e-5]
        table[name]=[[bounds(k/20.,h) for k in range(20,101)] for h in (.06,.19)]
    np.savez_compressed(ROOT/"facades.npz",**table)
    print("mesh bounds",len(table),digest(ROOT/"facades.npz"))
if __name__=="__main__":bake()
