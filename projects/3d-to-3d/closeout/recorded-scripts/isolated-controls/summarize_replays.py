import csv,sys,math,json
from pathlib import Path
from statistics import mean
import numpy as np
from c2_layout import sample_layout
from quad_tracking_env import TARGET_CUBE_SIDE_M
from multi_pillar_env import FreeFlightC2QuadTracking
from tracking_env import Pose,pillar_clearance

p, prev=map(Path,sys.argv[1:])
analysis=json.loads((prev/'degradation-diagnostic.json').read_text())
cases={x['seed']:x for x in analysis['cases']}
known={}
for seed,record in cases.items():
    rng=np.random.default_rng(seed)
    rng.uniform(.60,.95,4);rng.choice([-1,1]);rng.uniform(.11,.20)
    layout=sample_layout(rng,.05,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',require_interior_encounters=True)
    index=record['physical_collision_pillar']-1
    pillar=layout.pillars[index]
    event=next(e for e in layout.encounters if e.pillar_index==index)
    yaw=float(layout.yaw[event.sample_index])
    cos,sin=math.cos(yaw),math.sin(yaw)
    sign=record['impact']['transverse_side']
    known[seed]=(pillar,cos,sin,sign,yaw)

hypotheses={}
pending=[]
args=(p/'first-round.txt',p/'phase-round.txt',p/'full-phase.txt',p/'confirmation.txt',p/'hard-case.txt')
for input_file in args:
    for line in input_file.read_text().splitlines():
        mode,s,w=line.split()
        seed=int(s)
        folder=p/f'seed-{seed}-{mode}'
        status=folder/'succeeded'
        if not status.exists():
            pending.append({'seed':seed,'mode':mode,'failed':(folder/'failed').exists()})
            continue
        path=folder/f'attempt-{status.read_text().strip()}'
        info=json.loads((path/'evaluation.json').read_text())['results'][0]
        rows=list(csv.DictReader((path/'trace.csv').open()))
        assert len(rows)==info['steps']
        pillar,cos,sin,sign,yaw=known[seed]
        tr=cases[seed]['impact']['time']
        extent=(abs(math.cos(yaw-pillar.yaw))*pillar.half_size[0]+abs(math.sin(yaw-pillar.yaw))*pillar.half_size[1]
                +math.hypot(*FreeFlightC2QuadTracking.collision_half_size))
        def geometry(r):
            x,y=float(r['x']),float(r['y'])
            dx,dy=x-pillar.x,y-pillar.y
            local_x,local_y=pillar.local_xy(x,y)
            clearance=pillar_clearance(Pose(local_x,local_y,float(r['yaw'])-pillar.yaw),
                body_half_size=FreeFlightC2QuadTracking.collision_half_size,pillar_half_size=pillar.half_size)
            return (dx*cos+dy*sin,(-dx*sin+dy*cos)*sign,clearance)
        window=[(float(x['time']),*geometry(x),int(float(x['c2_active_pillar']))) for x in rows if tr-6<=float(x['time'])<=tr+8]
        pass_time=next((x[0] for x in window if x[1]>extent and x[2]>0),None)
        nearest=min((x[3] for x in window if abs(x[1])<=extent+.1),default=None)
        impact_true=bool(info['collision'])
        at_original_pillar=impact_true and geometry(rows[-1])[2]<1e-6
        action_stats={}
        if 'shadow_lateral' in rows[0]:
            pre=[r for r in rows if tr-3<=float(r['time'])<tr]
            for k,scale in [('forward',.75),('lateral',1.),('yaw',1.5),('vertical',.6)]:
                action_stats[k]=dict(primary_minus_shadow=scale*mean(float(r['primary_'+k])-float(r['shadow_'+k]) for r in pre)) if pre else {}
        selected_mode=mode not in {'512','140','173'}
        distinct_steps=sum(r.get('substitution_applied')=='True' for r in rows)
        assert bool(distinct_steps)==selected_mode
        record={'full_candidate_passed':len(rows)==info['episode_duration_steps'] and not info['collision'] and info['route_checkpoints_reached']==4 and info['valid']>=.95,
                'original_pillar_cleared':pass_time is not None,'original_pillar_clear_time_s':pass_time,
                'original_pillar_contact':at_original_pillar,'original_pillar_min_planar_clearance_m':nearest,
                'impact_time_s':len(rows)*.05 if impact_true else None,'episode_duration_s':len(rows)*.05,
                'checkpoints':info['route_checkpoints_reached'],'valid_rate':info['valid'],'applied_steps':distinct_steps,
                'paired_outputs_last_3s_before_original_impact':action_stats}
        last_five=[r for r in rows if tr-5<=float(r['time'])<=tr]
        record['mean_executed_commands_last_5s_before_original_impact']={
            k:mean(float(r[k]) for r in last_five) for k in ('v','lateral','omega','vz','distance')
        } if last_five else None
        if mode=='512':
            assert at_original_pillar and abs(len(rows)*.05-tr)<1e-6
            for field in ['v','lateral','omega','vz','z','target_z','distance']:
                assert abs(float(rows[-1][field])-cases[seed]['impact'][field])<1e-5,(seed,field)
        hypotheses.setdefault(seed,{})[mode]=record

files=['side-and-optimizer.json','paired-pillar-gates.json']
sides,gates=[json.loads((p/x).read_text()) for x in files]
output={'replay_by_seed':hypotheses,'pending_replays':pending,'side_and_optimizer':sides,'paired_pillar_gate_data':gates,
        'diagnostic_notes':{'unchanged':['training data and checkpoints','environment configurations','reward during replays'],
                            'baseline':'Round 512 runs use exact saved RGB policy with round 173 in shadow on the same RGB history.',
                            'interventions':'Temporary substitution of specified action outputs made by round 173 (or by 512 in reverse mode) on the same current RGB observation and each network\'s own recurrent state.',
                            'time_windows':{str(s):{'full':w.split(','),'early':'[t_hit-6,t_hit-3)','late':'[t_hit-3,t_hit+2)'} for _,s,w in (line.split() for line in (p/'first-round.txt').read_text().splitlines()) if _=='512'},
                            'scope':'Three collision seeds chosen for different C2 routes and encounter indices, plus two fourth-encounter exploratory repeats. Side stats use all 100 paired seeds.',
                            'qualifier':'Approximate KL logs are rollout/minibatch diagnostics. Original hourly training checkpoints other than rounds 140, 173, 512 were unavailable.'}}
(p/'isolated-causes.json').write_text(json.dumps(output,indent=2)+'\n')
for seed,c in hypotheses.items():
    print(seed,' '.join(f'{mode}:{v["original_pillar_cleared"]}/{v["full_candidate_passed"]}/{v["impact_time_s"]}' for mode,v in c.items()))
print('pending',pending)

