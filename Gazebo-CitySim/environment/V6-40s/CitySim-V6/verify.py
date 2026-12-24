"""Verify every saved trajectory. No GPU or simulator rollout required."""
from collections import Counter
import json,math,hashlib
import numpy as np
from v6 import digest,BANK,SITES,DT,H,blocked_by_post,focus_box,ROOT
from generate import audit,shape_check,SPLITS,GEO_FILE,METRICS
from design import route,actions

def verify():
    assert blocked_by_post(-2,0,2,0,0,0)
    assert not blocked_by_post(-2,.18,3,.18,0,0)
    assert not blocked_by_post(-2,0,-1,0,0,0)
    m=json.loads((BANK/"manifest.json").read_text())
    assert m["geometry_sha256"]==digest(GEO_FILE)
    assert m["facades_sha256"]==digest(ROOT/"facades.npz")
    seen,seeds,used=set(),set(),set()
    buildings=set()
    for name,(sites,n,start) in SPLITS.items():
        file=BANK/(name+".npz")
        assert m[name]["sha256"]==digest(file)
        assert not used.intersection(sites)
        used.update(sites)
        with np.load(file,allow_pickle=False) as f:
            d={k:f[k] for k in f.files}
        assert d["poses"].shape==(n,H+1,4) and d["starts"].shape==(n,4)
        assert set(d["site"])==set(sites)
        counts=Counter(d["mode"].tolist())
        assert len(counts)==6 and counts["building_R"]==counts["building_L"]==n//4
        names={str(v) for v in d["object_name"] if not v.startswith("v6_lamp_")}
        assert names.isdisjoint(buildings)
        buildings.update(names)
        for i in range(n):
            args=d["params"][i].tolist()
            args[0]=int(args[0])
            t,p,w=route(*args)
            assert np.isfinite(t).all() and np.array_equal(t,d["poses"][i])
            assert np.array_equal(p[0],d["starts"][i]) and np.array_equal(w,d["window"][i])
            per=min(16,(n-32*(i//32))//2)
            seed=start+16*(i//32)+(i%32)%per+(5600 if i%32>=per else 0)
            assert d["site"][i]==args[0] and d["seeds"][i]==seed
            key=hashlib.sha256(t.tobytes()).digest()
            assert key not in seen and seed not in seeds
            seen.add(key)
            seeds.add(seed)
            assert focus_box(args[0],args)[0]==d["object_name"][i]
            check=shape_check(t,p,w,args) if args[4]==90 else audit(t,p,w,args[0])
            assert check and np.allclose(check,d["metrics"][i],atol=1e-9)
            assert w[0]<=check[6]<=w[1]
            # Independently integrate the 4 normalized commands and check yaw, XYZ.
            a=actions(p).astype(np.float32).astype(np.float64)
            da=a[:,2]*1.5*DT
            yaw=p[0,2]+np.r_[0,np.cumsum(da)]
            uv=(.75*(a[:,0]+1)+1j*a[:,1])*DT*np.sinc(da/(2*np.pi))
            xy=p[0,0]+1j*p[0,1]+np.r_[0,np.cumsum(uv*np.exp(1j*(yaw[:-1]+da/2)))]
            z=p[0,3]+np.r_[0,(DT*.8*a[:,3]).cumsum()]
            assert np.max(abs(p-np.column_stack((xy.real,xy.imag,yaw,z))))<.0001
        print(name,n,counts,"PASS")
    print("Verified",len(seen),"unique scenarios, spatial splits, visibility, pursuit and witness feasibility.")

if __name__=="__main__":
    verify()
