from pathlib import Path
import os, csv, json, itertools, math, hashlib
import numpy as np
from mixed_course import new_mixed_route
job=Path(os.environ['JOB'])
prior=Path(os.environ['PRIOR'])
report={}
def calc(root):
    q=json.loads((root/'summary.json').read_text())
    assert q['sha256']==hashlib.sha256(Path(q['model']).read_bytes()).hexdigest()
    es={e['seed']:e for e in q['episodes']}
    ev=[]
    info={}
    for file in q['files']:
        d=Path(file)
        cfg=json.loads((d.parent/'config.json').read_text())
        assert cfg['right_angle_radius_m']==1.5 and not cfg.get('radius_curriculum') and not cfg.get('joint_curriculum')
        with d.open() as f:
            for s, rows in itertools.groupby(csv.DictReader(f),lambda x:int(x['seed'])):
                rows=list(rows)
                e=es[s]
                r=new_mixed_route(np.random.default_rng(s))
                assert len(rows)==e['steps']
                xy=np.array([(float(x['target_x']),float(x['target_y'])) for x in rows])
                assert np.max(np.abs(xy-r.xy[1:1+len(rows)]))<1e-5
                valid=np.array([x['tracked_los']=='True' for x in rows])
                inside=np.array([x['reward_in_fov']=='True' for x in rows])
                clear=np.array([x['clear_los']=='True' for x in rows])
                assert valid.sum()==e['tracked'] and clear.sum()==e['clear']
                first=next((i for i in range(len(rows)) if not inside[i]),None)
                # Count stable recovery only after entrance with recent valid tracking.
                desc=[]
                for p in sorted(e['passages'],key=lambda p:p['enter']):
                    t=r.tunnels[p['portal']]
                    kind='90' if t.kind=='arc' and abs(t.turns[0])==math.pi/2 else t.kind
                    start=int(round(p['enter']*20))-1
                    end=int(round(p['exit']*20))-1
                    enter_ok=len(rows)>start and valid[max(0,start-20):start].sum()>=5 and not (clear[max(0,start-20):start]&~valid[max(0,start-20):start]).any()
                    ev.append(dict(seed=s,kind=kind,reached=p['reached'],regained=p['success'],clean=bool(enter_ok),entered=len(rows)>start))
                    desc.append([kind,round(math.degrees(t.turns[0])),p['enter'],p['exit'],p['success']])
                info[s]=dict(passed=e['passed'],steps=e['steps'],tracking=e['tracking'],outside=e['out_of_bounds'],first_off_camera=(first+1)/20 if first is not None else None,passages=desc)
    groups={}
    for group in ['90','s','arc','line']:
        items=[v for v in ev if v['kind']==group]
        groups[group]={key:sum(bool(v[key]) for v in items) for key in ['entered','reached','regained','clean']}
        groups[group].update(planned=len(items),clean_regained=sum(v["regained"] and v["clean"] for v in items))
    return dict(summary=q['summary'],groups=groups,episodes=info)
for name in ['screen8','screen16','screen30','paired16']:
    if not (job/name/'pair.json').exists():continue
    file=job/name/'details.json'
    if file.exists():report[name]=json.loads(file.read_text())
    else:
        report[name]={tag:calc(path/name) for tag,path in [('prior',prior),('joint',job)]}
        file.write_text(json.dumps(report[name],indent=2))
    q=report[name]
    print(name)
    for v in q:
        e=q[v]
        print(v,e['summary']['passed'],round(e["summary"]["tracking"],4),[(k,e['groups'][k]['regained'],e['groups'][k]['reached'],e['groups'][k]['planned']) for k in ['90','s']])
(job/'comparison.json').write_text(json.dumps(report,indent=2))

