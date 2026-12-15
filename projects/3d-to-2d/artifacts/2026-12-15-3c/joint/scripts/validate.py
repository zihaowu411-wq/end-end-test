import os,numpy as np,math,collections,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from mixed_course import JOINT_S_TURNS,new_mixed_route,REAR_MIN_GAP_M
def sample(arg):
    r,i=arg
    a=new_mixed_route(np.random.default_rng(i),corner_radius=r,joint=True)
    assert a.minimum_clearance>=REAR_MIN_GAP_M and len(a.xy)==2001 and len(a.solids)==14 and len(a.detours)==2
    assert abs(a.tunnels[2].turns[0])==math.pi/2
    hits={j:np.flatnonzero(t.membership(a.xy)) for j,t in enumerate(a.tunnels) if t.membership(a.xy).any()}
    assert 2 in hits and (3 in hits or 4 in hits)
    for j in [3,4]:
        lo,hi=JOINT_S_TURNS[r]
        assert lo<=abs(math.degrees(a.tunnels[j].turns[0]))<=hi
    return r,i,a.minimum_clearance,len(hits),int(0 in hits),int(a.tunnels[2].turns[0]>0),int(hits[2][0]<min(hits[j][0] for j in (3,4) if j in hits))
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        values=list(pool.map(sample,[(r,i) for r in JOINT_S_TURNS for i in range(17,113)],chunksize=4))
    for r in JOINT_S_TURNS:
        v=[e for e in values if e[0]==r]
        print('radius',r,'count',len(v),'min gap',min(e[2] for e in v),'crossings',collections.Counter(e[3] for e in v),'line, left, corner_first',np.sum([e[4:] for e in v],axis=0))
    (Path(os.environ['JOB'])/'routes.json').write_text(json.dumps(values))

