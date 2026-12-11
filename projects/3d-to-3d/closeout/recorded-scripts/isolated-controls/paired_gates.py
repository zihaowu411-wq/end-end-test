import csv,io,tarfile,sys,json,math
from pathlib import Path
from statistics import mean,median
import numpy as np
from c2_layout import sample_layout
from quad_tracking_env import TARGET_CUBE_SIDE_M
dest,previous,best=(Path(v) for v in sys.argv[1:])
archive=Path('/root/autodl-tmp/repos/end-end-test/artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2')
data=json.loads((previous/'degradation-diagnostic.json').read_text())
failed={(d['seed'],d['physical_collision_pillar']) for d in data['cases'] if d['fixed_by_173']}
episode_layout={}
geometry={}
for seed in range(28400,28500):
    rng=np.random.default_rng(seed)
    rng.uniform(.60,.95,4); rng.choice([-1,1]); rng.uniform(.11,.20)
    route=sample_layout(rng,.05,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',require_interior_encounters=True)
    episode_layout[seed]=route
    for e in route.encounters:
        p=route.pillars[e.pillar_index]
        yaw=float(route.yaw[e.sample_index])
        c,s=math.cos(yaw),math.sin(yaw)
        tx,ty=route.xy[e.sample_index]-np.array([p.x,p.y])
        sign=int(np.sign(-tx*s+ty*c))
        geometry[seed,e.pillar_index+1]=(p.x,p.y,c,s,sign,e.sample_index*.05)

def baseline_streams():
    with tarfile.open(archive/'evaluation-traces.tar.gz','r|gz') as f:
        for member in f:
            if member.isfile() and member.name.endswith('/trace.csv'):
                with io.StringIO(f.extractfile(member).read().decode('utf-8'),newline='') as stream: yield stream
def best_streams():
    for p in sorted(best.glob('part-??/trace.csv')):
        with p.open(newline='') as stream: yield stream
gates=(-4,-3,-2,-1.5,-1)
raw={}
for key,streams in [('512',baseline_streams()),('173',best_streams())]:
    result={}
    for stream in streams:
        for row in csv.DictReader(stream):
            idx=int(float(row['c2_active_pillar']))
            if idx<1: continue
            k=(int(row['seed']),idx)
            px,py,c,s,sign,expected_time=geometry[k]
            time=float(row["time"])
            if not expected_time-12 <= time <= expected_time+9: continue
            dx,dy=float(row['x'])-px,float(row['y'])-py
            long,side=dx*c+dy*s,sign*(-dx*s+dy*c)
            if abs(side)>3.5: continue
            for gate in gates:
                error=abs(long-gate)
                if error>.055: continue
                o=result.get((k,gate))
                if o is not None and (o["gate_error"]<=error or time>o["first_sample_time"]+.4): continue
                ang=float(row['yaw']); v=float(row['v']); lateral=float(row['lateral'])
                forward_out=sign*(-math.cos(ang)*s+math.sin(ang)*c)*v
                lateral_out=sign*(math.sin(ang)*s+math.cos(ang)*c)*lateral
                result[k,gate]={'gate_error':error,'time':time,'first_sample_time':time if o is None else o['first_sample_time'],'outward_offset':side,'body_lateral':lateral,
                                 'total_outward':forward_out+lateral_out,'forward_outward':forward_out,'lateral_outward':lateral_out,
                                 'v':v,'yaw_rate':float(row['omega']),'vertical':float(row['vz']),'distance':float(row['distance'])}
    raw[key]=result
both=raw['512'].keys() & raw['173'].keys()
groups={}
for gate in gates:
    for sign in (1,-1):
        for sample in ('all','fixed_by_173'):
            keys=[(k,g) for k,g in sorted(both) if g==gate and geometry[k][-2]==sign and (sample=='all' or k in failed)]
            if not keys: continue
            metrics={}
            for m in raw['512'][keys[0]].keys()-{'gate_error','time','first_sample_time'}:
                a=[raw['173'][i][m] for i in keys]
                b=[raw['512'][i][m] for i in keys]
                d=[y-x for x,y in zip(a,b)]
                metrics[m]={'173':mean(a),'512':mean(b),'mean_difference':mean(d),'median_difference':median(d),
                            'cases_with_decrease':sum(x<0 for x in d)}
            groups[f'{gate}/{sign}/{sample}']={'count':len(keys),'metrics':metrics}
(dest/'paired-pillar-gates.json').write_text(json.dumps(groups,indent=2)+'\n')
for k,x in groups.items():
    m=x['metrics']
    print(k,x['count'],*[f'{v}:{m[v]["mean_difference"]:+.3f}({m[v]["cases_with_decrease"]})' for v in ('outward_offset','body_lateral','forward_outward','lateral_outward','total_outward','distance')])

