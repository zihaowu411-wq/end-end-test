import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from c2_layout import sample_layout
from quad_tracking_env import TARGET_CUBE_SIDE_M,ObstacleVerticalMotion

def scenario(seed):
    rng=np.random.default_rng(seed)
    rng.uniform(.60,.95,4)
    rng.choice([-1,1])
    rng.uniform(.11,.20)
    layout=sample_layout(rng,.05,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',require_interior_encounters=True)
    rng.uniform(*ObstacleVerticalMotion.target_amplitude_m)
    rng.uniform(*ObstacleVerticalMotion.crossing_speed_mps)
    vertical=int(rng.choice((-1,1)))
    events=[]
    for i,event in enumerate(layout.encounters,1):
        obstacle=layout.pillars[event.pillar_index]
        yaw=float(layout.yaw[event.sample_index])
        tangent=(math.cos(yaw),math.sin(yaw))
        tx,ty=layout.xy[event.sample_index]
        direction=1 if -(tx-obstacle.x)*tangent[1]+(ty-obstacle.y)*tangent[0]>0 else -1
        events.append(dict(index=i,pillar=event.pillar_index+1,side=direction,time_s=event.sample_index*.05,
                           center=[obstacle.x,obstacle.y],yaw=obstacle.yaw,half_size=obstacle.half_size,cos=tangent[0],sin=tangent[1]))
    return dict(seed=seed,route=layout.kind,first_side=events[0]['side'],first_vertical=vertical,obstacles=events)

def panel(lo,count_per_group):
    picked=defaultdict(list)
    for seed in range(lo,lo+1000):
        s=scenario(seed)
        k=(s['route'],s['first_side'],s['first_vertical'])
        if len(picked[k])<count_per_group: picked[k].append(s)
        if len(picked)==8 and all(len(v)==count_per_group for v in picked.values()):
            break
    assert len(picked)==8 and all(len(v)==count_per_group for v in picked.values())
    return sorted((s for items in picked.values() for s in items),key=lambda s:s['seed'])

if __name__=='__main__':
    out=Path(sys.argv[1])
    screening,confirmation=panel(32000,2),panel(33000,4)
    capture=[next(x['seed'] for x in screening if x['route']==route and x['first_side']==side)
             for route,side in [('weave',1),('figure-eight',-1)]]
    (out/'evaluation-panels.json').write_text(json.dumps(dict(screening=screening,confirmation=confirmation,capture=capture),indent=2)+'\n')
    for name,items in [('screening',screening),('confirmation',confirmation)]:
        print(name,len(items),[x['seed'] for x in items],flush=True)

