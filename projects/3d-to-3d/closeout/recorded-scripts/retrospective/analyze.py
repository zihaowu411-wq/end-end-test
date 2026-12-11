import csv,gzip,io,json,math,re,sys,tarfile
from pathlib import Path
from statistics import mean,median
import numpy as np
from c2_layout import sample_layout
from multi_pillar_env import FreeFlightC2QuadTracking
from quad_tracking_env import TARGET_CUBE_SIDE_M
from tracking_env import Pose, pillar_clearance

root=Path('/root/autodl-tmp/repos/end-end-test')
archive=root/'artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2'
recent=Path('/root/autodl-tmp/results/c2-round-173-eval-Mnyprz6s')/'final-evaluation'
video=Path('/root/autodl-tmp/results/c2-degradation-replay-ppfralNP')
run=Path(sys.argv[1])
dt=.05
old=json.loads((archive/'evaluation-512.json').read_text())
new=json.loads((recent/'c2-round-173-evaluation.json').read_text())
assert old['configuration']==new['source_training_config']
final_by_seed={r['seed']:r for r in old['results']}
best_by_seed={r['seed']:r for r in new['results']}
assert set(final_by_seed)==set(best_by_seed)==set(range(28400,28500))
affected={seed for seed,e in final_by_seed.items() if e['collision']}
assert len(affected)==23
fields=('time','distance','bearing','x','y','target_x','target_y','z','target_z','yaw','v','lateral','omega','vz',
        'target_speed','pillar_clearance_m','safety_factor','unshaped_reward','transverse_shaping_reward','reward',
        'vertical_elevation_deg','transverse_gap_m','transverse_side','transverse_side_weight','c2_active_pillar',
        'route_checkpoints_reached','target_vz','c2_encounters_advanced')
flags=('visible','occluded','valid','collision')

def consume(stream,out):
    for raw in csv.DictReader(stream):
        seed=int(raw['seed'])
        if seed not in affected:
            continue
        row={k:float(raw[k]) for k in fields}
        row.update({k:raw[k]=='True' for k in flags})
        out.setdefault(seed,[]).append(row)

traces={}
with tarfile.open(archive/'evaluation-traces.tar.gz','r|gz') as f:
    traces['round_512']={}
    for member in f:
        assert member.name.endswith('/trace.csv')
        with io.StringIO(f.extractfile(member).read().decode('utf-8'),newline='') as stream:
            consume(stream,traces['round_512'])
traces['round_173']={}
for path in sorted(recent.glob('part-??/trace.csv')):
    with path.open(newline='') as stream:
        consume(stream,traces['round_173'])
assert set(traces['round_512'])==set(traces['round_173'])==affected

def layout_for(seed,rows):
    rng=np.random.default_rng(seed)
    rng.uniform(.60,.95,4)
    rng.choice([-1,1])
    rng.uniform(.11,.20)
    x=sample_layout(rng,dt,math.hypot(TARGET_CUBE_SIDE_M/2,TARGET_CUBE_SIDE_M/2),mode='mixed',
                    require_interior_encounters=True)
    expected=np.array([(a['target_x'],a['target_y']) for a in rows])
    assert np.allclose(expected,x.xy[1:len(rows)+1],atol=1e-7,rtol=0),seed
    return x

def clear(row,p):
    x,y=p.local_xy(row['x'],row['y'])
    return pillar_clearance(Pose(x,y,row['yaw']-p.yaw),body_half_size=FreeFlightC2QuadTracking.collision_half_size,
                            pillar_half_size=p.half_size)

def snapshot(row):
    return {k:row[k] for k in ('time','distance','bearing','z','target_z','v','lateral','omega','vz','visible','occluded',
                               'collision','pillar_clearance_m','vertical_elevation_deg','transverse_gap_m',
                               'c2_active_pillar','transverse_side_weight','transverse_side','route_checkpoints_reached')}
def range_avg(rows,keys):
    return {k:mean(r[k] for r in rows) for k in keys}

def discounted(rows):
    gamma=old['configuration']['gamma']
    return dict(total=sum(gamma**i*r['reward'] for i,r in enumerate(rows)),
                tracking=sum(gamma**i*r['unshaped_reward'] for i,r in enumerate(rows)),
                first_10s=sum(gamma**i*r['reward'] for i,r in enumerate(rows[:200])))

pairs=[]
for seed in sorted(affected):
    a,b=(traces[k][seed] for k in ('round_173','round_512'))
    assert len(a)==best_by_seed[seed]['steps'] and len(b)==final_by_seed[seed]['steps']
    for u,v in zip(a,b):
        assert all(abs(u[k]-v[k])<1e-8 for k in ('time','target_x','target_y','target_z')),(seed,u['time'])
    impact=b[-1]
    assert impact['collision']
    layout=layout_for(seed,b)
    pilot=FreeFlightC2QuadTracking
    nearest=min(range(len(layout.pillars)),key=lambda i:clear(impact,layout.pillars[i]))
    pillar=layout.pillars[nearest]
    assert abs(clear(impact,pillar)-impact['pillar_clearance_m'])<1e-6,(seed,impact)
    event=next((e for e in layout.encounters if e.pillar_index==nearest),None)
    event_index=None if event is None else layout.encounters.index(event)+1
    tick=len(b)-1
    j=min(tick,len(a)-1)
    awin,bwin=a[max(0,j-19):j+1],b[max(0,tick-19):tick+1]
    result=dict(seed=seed,route=final_by_seed[seed]['route_mode'],fixed_by_173=best_by_seed[seed]['success_at_95_percent'],
      physical_collision_pillar=nearest+1,planned_encounter_number=event_index,impact=snapshot(impact),
      action_means_1s_before_512_impact=dict(round_173=range_avg(awin,('v','lateral','omega','vz','distance','visible','valid')),
            round_512=range_avg(bwin,('v','lateral','omega','vz','distance','visible','valid'))),
      preimpact_minimum_clearance_same_time=dict(round_173=min(clear(r,pillar) for r in awin),
                                       round_512=min(clear(r,pillar) for r in bwin)),
      return_discounted=dict(round_173=discounted(a),round_512=discounted(b)),
      visible_fraction_during_executed_route_512=mean(row['visible'] for row in b),
      valid_fraction_during_executed_route_512=mean(row['valid'] for row in b))
    if event is not None:
        yaw=float(layout.yaw[event.sample_index])
        forward=np.asarray((math.cos(yaw),math.sin(yaw)))
        lateral=np.asarray((-forward[1],forward[0]))
        center=np.asarray((pillar.x,pillar.y))
        sign=float(np.sign(np.dot(layout.xy[event.sample_index]-center,lateral)))
        assert abs(sign)==1
        outward=sign*lateral
        def xloc(r,axis): return float(np.dot(np.asarray((r['x'],r['y']))-center,axis))
        def aligned(rows,idx):
            row=rows[idx]
            sample=rows[max(0,idx-19):idx+1]
            forwards=[]; laterals=[]
            for r in sample:
                past=math.cos(r['yaw']),math.sin(r['yaw'])
                forwards.append(r['v']*float(np.dot(past,outward)))
                laterals.append(r['lateral']*float(np.dot((-past[1],past[0]),outward)))
            def projected_half_width(angle, half):
                return abs(math.sin(angle))*half[0]+abs(math.cos(angle))*half[1]
            margin=xloc(row,outward)-projected_half_width(pillar.yaw-yaw,pillar.half_size)-projected_half_width(row['yaw']-yaw,pilot.collision_half_size)
            return dict(at_s=row['time'],outward_offset_m=xloc(row,outward),projected_lateral_clearance_m=margin,
                         planar_clearance_m=clear(row,pillar),forward_channel_outward_component_mps=mean(forwards),
                         lateral_channel_outward_component_mps=mean(laterals),
                         measured_outward_velocity_mps=(xloc(row,outward)-xloc(rows[max(0,idx-20)],outward))/(dt*min(idx,20)))
        # Align closest with the same longitudinal gate, around the same obstacle encounter.
        l=max(20,tick-160)
        h=min(len(a),tick+161)
        if h>l:
            matched=min(range(l,h),key=lambda i:abs(xloc(a[i],forward)-xloc(impact,forward)))
            result['aligned_at_impact_longitudinal_coordinate']=dict(
                original_round_173=aligned(a,matched),final_round_512=aligned(b,tick),
                difference_in_gate_position_m=abs(xloc(a[matched],forward)-xloc(impact,forward)))
            result['gates_before_final_impact']={}
            for delta in (0,.5,1,2,3,4,5):
                gate=xloc(impact,forward)-delta
                sa=min(range(max(20,matched-230),matched+1),key=lambda i:abs(xloc(a[i],forward)-gate))
                sb=min(range(max(20,tick-230),tick+1),key=lambda i:abs(xloc(b[i],forward)-gate))
                if max(abs(xloc(a[sa],forward)-gate),abs(xloc(b[sb],forward)-gate))>.08:
                    continue
                al=aligned(a,sa);bl=aligned(b,sb)
                for k in ('distance','bearing','v','lateral','omega','vz','target_x','target_y','target_z','z','unshaped_reward','transverse_shaping_reward','reward','transverse_gap_m','transverse_side_weight','c2_active_pillar'):
                    al[k]=a[sa][k];bl[k]=b[sb][k]
                result['gates_before_final_impact'][str(delta)]={'round_173':al,'round_512':bl}
        approach=[row for row in b if int(row['c2_active_pillar'])==nearest+1
                    and row['transverse_side_weight']>=.99 and row['transverse_side']==sign]
        result['correct_side_full_weight_lead_s']=impact['time']-approach[0]['time'] if approach else None
    pairs.append(result)

fixed=[r for r in pairs if r['fixed_by_173']]
known=[r for r in fixed if 'aligned_at_impact_longitudinal_coordinate' in r and r['aligned_at_impact_longitudinal_coordinate']['difference_in_gate_position_m']<.08]
def compact(rows):
    return dict(count=len(rows),impact_visible=sum(r['impact']['visible'] for r in rows),
          within_gap_at_impact=sum(1.5<=r['impact']['distance']<=2.5 for r in rows),
          zero_clearance_at_impact=sum(r['impact']['pillar_clearance_m']<1e-6 for r in rows),
          mean_given_observed_prewindow_visibility=mean(r['action_means_1s_before_512_impact']['round_512']['visible'] for r in rows),
          valid_fraction_only_executed_mean=mean(r['valid_fraction_during_executed_route_512'] for r in rows),
          planned_pillar_collisions=sum(r['planned_encounter_number'] is not None for r in rows),
          correctly_activated_full_weight=sum(r.get('correct_side_full_weight_lead_s') is not None for r in rows),
          discount_return_better_on_512=sum(r['return_discounted']['round_512']['total']>r['return_discounted']['round_173']['total'] for r in rows),
          discounted_return_round_173=mean(r['return_discounted']['round_173']['total'] for r in rows),
          discounted_return_round_512=mean(r['return_discounted']['round_512']['total'] for r in rows))
def aligned_stats(rows):
    fields=('outward_offset_m','projected_lateral_clearance_m','planar_clearance_m','forward_channel_outward_component_mps',
            'lateral_channel_outward_component_mps','measured_outward_velocity_mps')
    return {name:{f:mean(r['aligned_at_impact_longitudinal_coordinate'][name][f] for r in rows) for f in fields}
            for name in ('original_round_173','final_round_512')} if rows else {}

log=gzip.open(archive/'train.log.gz','rt').read()
pat=re.compile(r'steps=(\d+) mean_return_20=([\d.\-]+) training_valid_rate=([\d.]+)% training_visible_rate=([\d.]+)% training_collisions=(\d+)/(\d+) training_passed_episodes=(\d+)/(\d+)')
train=[]
for m in pat.finditer(log):
    if int(m[6])==20:
        train.append(dict(round=(int(m[1])-2637824-1)//2048,valid=float(m[3]),collisions=int(m[5]),passed=int(m[7]),mean_return=float(m[2])))
current=0; stopped={}
for line in log.splitlines():
    match=re.search(r'\|\s+iterations\s+\|\s+(\d+)',line)
    if match:current=int(match[1])
    stop=re.search(r'Early stopping at step (\d+) due to reaching max kl: ([.\d]+)',line)
    if stop:stopped[current]=(int(stop[1]),float(stop[2]))
rounds=[64,128,173,225,258,322,353,384,406,428,463,496,511]
windows={i:min(train,key=lambda r:abs(r['round']-i)) for i in rounds}
kl={}
for lo,hi in ((1,173),(174,512),(350,450),(451,512)):
    h=[stopped[i] for i in range(lo,hi+1) if i in stopped]
    kl[f'{lo}-{hi}']=dict(rounds=hi-lo+1,stops=len(h),first_epoch=sum(i==0 for i,k in h),
                         median_printed_trigger_kl=median(k for i,k in h),highest_printed_trigger_kl=max(k for i,k in h))
video_result=json.loads((video/'video-replay.json').read_text())
assert video_result['round_512']['steps']==final_by_seed[28451]['steps'] and video_result['round_173']['steps']==best_by_seed[28451]['steps']
gate_table={}
metrics=('outward_offset_m','projected_lateral_clearance_m','planar_clearance_m',
  'distance','bearing','v','lateral','omega','measured_outward_velocity_mps',
  'forward_channel_outward_component_mps','lateral_channel_outward_component_mps')
for gate in ('5','4','3','2','1','0.5','0'):
    cases=[r['gates_before_final_impact'][gate] for r in known if gate in r['gates_before_final_impact']]
    gate_table[gate]={'count':len(cases)}
    if cases:
        gate_table[gate].update({name:{k:mean(p[name][k] for p in cases) for k in metrics} for name in ('round_173','round_512')})
        gate_table[gate]['count_lower_outward_offset_512']=sum(p['round_512']['outward_offset_m']<p['round_173']['outward_offset_m'] for p in cases)
        gate_table[gate]['count_shorter_following_distance_512']=sum(p['round_512']['distance']<p['round_173']['distance'] for p in cases)
        gate_table[gate]['count_bigger_inward_lateral_channel_512']=sum(p['round_512']['lateral_channel_outward_component_mps']<p['round_173']['lateral_channel_outward_component_mps'] for p in cases)
lead_times=[r['correct_side_full_weight_lead_s'] for r in pairs]
report=dict(all_512_collisions=compact(pairs),fixed_by_173=compact(fixed),matched_same_longitudinal_gate_count=len(known),
            aligned_group_means=aligned_stats(known),gate_means=gate_table,training_windows=windows,training_kl=kl,
            avoidance_activation_lead_s=dict(minimum=min(lead_times),median=median(lead_times),maximum=max(lead_times)),
            peak_kl_rounds=sorted((dict(round=i,epoch_index=stopped[i][0],kl=stopped[i][1]) for i in stopped),key=lambda x:-x["kl"])[:10],
            cases=pairs,control_known_retry_seed=video_result['seed'],latest_paired_summary=new['paired_vs_final_512'])
(run/'degradation-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
for k,v in report.items():
    if k not in ('cases','gate_means'): print(k,v)
for r in pairs:
    x=r.get('aligned_at_impact_longitudinal_coordinate',{})
    a=x.get('original_round_173',{});b=x.get('final_round_512',{})
    print(r['seed'],r['route'],r['planned_encounter_number'],r['impact']['time'],r['fixed_by_173'],
          r['impact']['c2_active_pillar'],r['physical_collision_pillar'],r['impact']['visible'],round(r['impact']['distance'],2),
          round(x.get('difference_in_gate_position_m',0),3),
          round(a.get('projected_lateral_clearance_m',0),3),round(b.get('projected_lateral_clearance_m',0),3),
          round(a.get('measured_outward_velocity_mps',0),3),round(b.get('measured_outward_velocity_mps',0),3))

