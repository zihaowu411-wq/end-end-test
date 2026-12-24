"""Make disjoint, deterministic CitySim V6 scenarios. No PPO scores in sampling."""
import os, json, math
from pathlib import Path
import numpy as np
from design import route,actions,write
from v6 import DT,BANK,SITES,digest,HALF,BODY,H,focus_box
GEO_FILE=Path(os.environ["V5"])/"tools/city.npz"
with np.load(GEO_FILE,allow_pickle=False) as g:
    OLD=np.concatenate((g["collision"],g["visual"]))
    NAMES=np.concatenate((g["collision_names"],g["visual_names"]))
with np.load(Path(__file__).with_name("facades.npz"),allow_pickle=False) as f:
    BOUNDS={k:f[k] for k in f.files}
SPLITS={"train":([1,3,5,7],4096,710000),"val":([0,8],128,720000),"test":([2,4,6],100,730000)}
METRICS=["body_gap_m","ray_gap_m","tracking_min_m","tracking_max_m","max_abs_action","pursuit_distance_m","pursuit_hit_step","target_vxy_max","target_vz_max","other_scene_gap_m"]
def pursuit(tgt,ref,win,site):
    # Unaware, speed-matched pure pursuit, evaluated only in XY. Same Z as target.
    # Equivalent to starting 2m behind at t=0 on the straight inbound tangent.
    a,b=win
    x,y=ref[a-2,:2]
    x,y=float(x),float(y)
    X,Y=SITES[site]
    steps=tgt[a-2:b+1,:2].tolist()
    prevx,prevy=steps[0]
    for k,(tx,ty) in enumerate(steps[1:],a-1):
        ds=math.hypot(tx-prevx,ty-prevy)
        dx,dy=prevx-x,prevy-y
        gain=ds/max(math.hypot(dx,dy),1e-8)
        x+=gain*dx
        y+=gain*dy
        d=math.hypot(x-X,y-Y)
        # Both .47 x .47 chassis and .34 x .34 post contain their incircles.
        if d<.395 and k>=a:
            return d,k
        prevx,prevy=tx,ty
    return None

def audit(t,p,win,site):
    if win[0]<1 or win[1]>=H or np.max(abs(np.vstack((p[:,:2],t[:,:2]))))>=49.0:
        return
    if t[:,3].min()<1.9 or t[:,3].max()>4.1:
        return
    v=np.diff(t,axis=0)/DT
    vxy=np.linalg.norm(v[:,:2],axis=1).max()
    vz=abs(v[:,3]).max()
    ctrl=abs(actions(p)).max()
    if ctrl>1 or vxy>.96 or vz>.7:
        return
    origin=SITES[site]
    left=p[:,:2]-origin
    right=t[:,:2]-origin
    diff=right-left
    gap=np.linalg.norm(diff,axis=1)
    if gap.min()<1.53 or gap.max()>2.05:
        return
    # Closest point on segment, with a circumscribed circle around the post.
    u=np.clip(-(left*diff).sum(1)/gap**2,0.,1.)
    ray=np.linalg.norm(left+u[:,None]*diff,axis=1).min()-math.sqrt(2)*HALF
    xy=np.vstack((left,right))
    body_gap=np.linalg.norm(np.maximum(abs(xy)-HALF,0.),axis=1).min()-BODY
    if ray<.15 or body_gap<.29:
        return
    # Reject if swept target, reference or intervening LOS could touch other
    # collision or visual geometry. Conservative segment AABBs at every tick.
    other=np.delete(np.array(SITES),site,axis=0)
    posts=np.stack([np.column_stack((other-HALF,np.zeros(len(other)))),
                    np.column_stack((other+HALF,np.full(len(other),7.24)))],axis=1)
    boxes=np.concatenate((OLD,posts))
    lo=np.column_stack((np.minimum(t[:,:2],p[:,:2]),t[:,3]))
    hi=np.column_stack((np.maximum(t[:,:2],p[:,:2]),t[:,3]))
    cand=boxes[((boxes[:,1]>=lo.min(0)-1.5)&(boxes[:,0]<=hi.max(0)+1.5)).all(1)]
    sep=1.5
    for lower,upper in cand:
        sep=min(sep,np.max(np.maximum(lower-hi,lo-upper),axis=1).min())
        if sep<BODY+.04:
            return
    hit=pursuit(t,p,win,site)
    if not hit:
        return
    return [body_gap,ray,gap.min(),gap.max(),ctrl,*hit,vxy,vz,sep-BODY]

def lamp(i,sites,first):
    seed=first+i
    rng=np.random.default_rng(seed)
    # Matched blocks of 4: right and left, corner and hairpin. Rotate streets.
    hairpin=(i%4)>=2
    sign=(-1,1)[i%2]
    site=sites[((i//4)+(i%4))%len(sites)]
    street=(i//(4*len(sites))+i%4)%4
    for trial in range(500):
        ang=rng.uniform(174,186) if hairpin else rng.uniform(155,165)
        q=street+((-sign*(ang-180)/2 if hairpin else 0.)+rng.uniform(-2.4,2.4))/90
        R=rng.uniform(1.14,1.24)
        ox=rng.uniform(.06,.17)
        oy=rng.uniform(-.29,-.15)
        v=rng.uniform(.72,.885)
        t0=rng.uniform(14.,21.)
        amp=rng.uniform(.77,1.02)*rng.choice([-1,1])
        period=rng.uniform(10.5,15.5)
        mod=0. if i//4%3==0 else rng.uniform(.025,.065)
        params=[site,q,sign,R,ang,ox,oy,v,t0,amp,period,mod,rng.uniform(0,6.28)]
        t,p,w=route(*params)
        metrics=audit(t,p,w,site)
        if metrics is not None:
            return dict(site=site,object_name=focus_box(site,params)[0],poses=t,starts=p[0],window=w,seeds=seed,params=params,metrics=metrics,
                        mode=("U" if hairpin else "corner")+("_L" if sign==1 else "_R"))
    raise RuntimeError((i,sites,first,"infeasible"))

def shape_check(t,p,w,args):
    site=int(args[0])
    name,center,half,corner=focus_box(site,args)
    if not (1<=w[0]<w[1]<H):return
    if np.max(abs(np.vstack((p[:,:2],t[:,:2]))))>=49: return
    if t[:,3].min()<1.90 or t[:,3].max()>4.10:return
    vv=np.diff(t,axis=0)/DT
    vxy=np.linalg.norm(vv[:,:2],axis=1).max()
    vz=abs(vv[:,3]).max()
    ctrl=abs(actions(p)).max()
    gap=np.linalg.norm(t[:,:2]-p[:,:2],axis=1)
    if vxy>.955 or vz>.70 or ctrl>.999 or gap.min()<1.53 or gap.max()>2.48:return
    # Conservative edge clearance for BOTH aircraft, with vertical mesh slicing.
    col=np.r_[np.subtract(center,half),np.add(center,half)]
    view,body=BOUNDS[name][:,np.rint(20*t[:,3]).astype(int)-20,:]
    def enclose(b):
        return np.maximum(-b[:,:2],-col[:2]),np.maximum(b[:,2:],col[2:])
    low,high=enclose(body)
    def sep(x):
        return np.linalg.norm(np.maximum(np.maximum(-low-x,x-high),0),axis=1)
    body_gap=min(sep(t[:,:2]).min(),sep(p[:,:2]).min())-BODY
    if body_gap<.047:return
    # Exact slab intersection of every witness-to-target segment vs inflated
    # active visual+collision bounds, including cases parallel to an edge.
    low,high=enclose(view)
    a=p[:,:2]
    d=t[:,:2]-a
    def blocked(m):
        dd=np.where(abs(d)<1e-11,1e-11,d)
        a0=(-low-m-a)/dd
        a1=(high+m-a)/dd
        return np.any(np.maximum(0,np.minimum(a0,a1).max(1))<=np.minimum(1,np.maximum(a0,a1).min(1)))
    if blocked(.04):return
    vname="".join(name.rsplit("_",1))
    boxes=OLD[(NAMES!=name)&(NAMES!=vname)]
    posts=np.array([[[x-HALF,y-HALF,0],[x+HALF,y+HALF,7.24]] for x,y in SITES])
    boxes=np.concatenate((boxes,posts))
    lo=np.column_stack((np.minimum(t[:,:2],p[:,:2]),t[:,3]))
    hi=np.column_stack((np.maximum(t[:,:2],p[:,:2]),t[:,3]))
    cand=boxes[((boxes[:,1]>=lo.min(0)-1.5)&(boxes[:,0]<=hi.max(0)+1.5)).all(1)]
    other=1.5
    for lower,upper in cand:
        other=min(other,np.max(np.maximum(lower-hi,lo-upper),axis=1).min())
        if other<BODY+.04:return
    x,y=p[0,:2].tolist()
    prev=t[0,:2].tolist()
    X,Y=center
    A,B=half
    for j,(tx,ty) in enumerate(t[1:w[1]+1,:2].tolist(),1):
        u,v=prev
        ds=math.hypot(tx-u,ty-v)
        k=ds/max(1e-8,math.hypot(u-x,v-y))
        x+=k*(u-x)
        y+=k*(v-y)
        prev=tx,ty
        distance=math.hypot(max(0,abs(x-X)-A),max(0,abs(y-Y)-B))
        if distance<.222:
            if j<w[0]:return
            return [body_gap,.04,gap.min(),gap.max(),ctrl,distance,j,vxy,vz,other-BODY]
    return None

def wall_sample(i,sites,first):
    seed=first+5600+i
    rng=np.random.default_rng(seed)
    sign=(-1,1)[i%2]
    site=sites[(i//2)%len(sites)]
    start_q=(i//(2*len(sites))+i%2)%4
    for trial in range(400):
        q=(start_q+trial)%4
        R=rng.uniform(.52,.605)
        entry,exit=rng.uniform(3.90,4.38,2)
        speed=rng.uniform(.675,.766)
        t0=rng.uniform(16.,21.5)
        off=rng.uniform(.31,.412)
        params=[site,q,sign,R,90,entry,exit,speed,t0,off,rng.uniform(13.,16.2),
                rng.uniform(.01,.034),rng.uniform(0,2*np.pi)]
        t,p,w=route(*params)
        metrics=shape_check(t,p,w,params)
        if metrics is not None:
            name=focus_box(site,params)[0]
            return dict(site=site,object_name=name,poses=t,starts=p[0],window=w,seeds=seed,
                 params=params,metrics=metrics,mode="building_"+("L" if sign==1 else "R"))
    raise RuntimeError(("building",i,sites,first))

def sample(i,sites,first,n):
    # Blocks of 16 for restoring the original lamp validation examples 0..15.
    block=i//32
    half=min(16,(n-block*32)//2)
    j=i%32
    return (lamp if j<half else wall_sample)(block*16+j%half,sites,first)

def generate():
    if any((BANK/(s+".npz")).exists() for s in SPLITS):
        raise FileExistsError("Use a fresh V6 directory to regenerate banks")
    docs={}
    for name in ["val","test","train"]:
        sites,n,seed=SPLITS[name]
        items=[sample(i,sites,seed,n) for i in range(n)]
        write(name,items)
        arr=np.array([x["metrics"] for x in items])
        docs[name]=dict(count=n,sites=sites,sha256=digest(BANK/(name+".npz")),
                        minimum=dict(zip(METRICS,arr.min(0))),maximum=dict(zip(METRICS,arr.max(0))))
        print(name,n,arr.min(0),arr.max(0),flush=True)
    docs.update(geometry_sha256=digest(GEO_FILE),obstacles="lamp+building",facades_sha256=digest(Path(__file__).with_name("facades.npz")),version="V6",hz=20,steps=H,
                params="site,q,sign,R,angle_deg,ox_or_entry,oy_or_exit,v,t0,amplitude_or_offset,period,mod,phase",metrics=METRICS)
    (BANK/"manifest.json").write_text(json.dumps(docs,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    generate()
