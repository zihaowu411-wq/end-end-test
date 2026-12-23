"""Evaluation at 20 Hz. Score tracking and visibility on unblocked camera-to-car segments."""
import csv,itertools,json
from pathlib import Path
from statistics import mean
import numpy as np
from corridors import REAR_STAGES, altitude_for, new_route
from course_sight import sight, RANGE_METRIC, TRACK_RADIUS_M
from ground_tracking_env import optical_lead_m, ROOF_BACK_M
from run_course import TRACK_MIN,OUT_VIS_MIN

def ratio(a,b):
    return float(a/b) if b else None

def episode(seed,rows,stage):
    route=new_route(stage,np.random.default_rng(seed))
    n=len(rows)
    def flag(key):
        return np.array([x[key]=='True' for x in rows])
    def nums(key):
        return np.array([float(x[key]) for x in rows])
    plan=len(route.xy)-1
    assert n==plan or rows[-1]['failed']=='True'
    assert np.max(abs(route.xy[1:n+1,0]-nums('target_x')))<1e-5
    if stage in REAR_STAGES:
        assert np.isfinite(nums('yaw')).all()
        nominal = optical_lead_m(altitude_for(stage)) + ROOF_BACK_M
        measured = np.hypot(nums("target_x")-nums("x"), nums("target_y")-nums("y"))
        expected = np.abs(measured - nominal)
        np.testing.assert_allclose(nums("distance"), measured, atol=1e-6)
        if "nominal_distance_m" in rows[0]:
            np.testing.assert_allclose(nums("nominal_distance_m"), nominal, atol=1e-6)
            np.testing.assert_allclose(nums("tracking_error_m"), expected, atol=1e-6)
        else:
            # Re-score archived yaw-enabled traces without mutating the source.
            rows = [dict(r, tracking_error_m=e) for r,e in zip(rows,expected)]
    blocks=(*route.solids,*(b for t in route.tunnels for b in t.components()))
    clear,view,valid=np.array([sight(r,blocks) for r in rows],dtype=bool).T
    assert not np.any(valid&~view) and not np.any(view&~clear)
    if stage in REAR_STAGES and "nominal_distance_m" in rows[0]:
        assert np.array_equal(clear,flag("clear_los"))
        assert np.array_equal(view,flag("visible_los"))
        assert np.array_equal(valid,flag("tracked_los")) and np.array_equal(valid,flag("valid"))
    free=~flag('target_in_tunnel')
    occluded=~clear
    delta=nums('delta_v_mps')
    inside=np.zeros(plan,bool)
    passages=[]
    for k,portal in enumerate(route.tunnels):
        mask=portal.membership(route.xy[1:])
        inside|=mask
        indices=np.flatnonzero(mask)
        if not len(indices):continue
        first,last=int(indices[0]),int(indices[-1])
        exit_frame=last+1
        reached=n>exit_frame
        # First 5 consecutive valid outside frames within 2 seconds after exit.
        delay=None
        for j in range(exit_frame,min(exit_frame+40,n)-4):
            if np.all((free&valid)[j:j+5]):
                delay=(j-exit_frame)/20
                break
        passages.append(dict(portal=k,kind=portal.kind,length=portal.width,enter=(first+1)/20,
                       exit=(exit_frame+1)/20,reached=bool(reached),delay=delay,success=delay is not None))
    assert np.array_equal(~free,inside[:n])
    vis=ratio(view.sum(),clear.sum())
    tr=ratio(valid.sum(),clear.sum())
    complete=n==plan and not flag('failed').any()
    passed=bool(complete and tr is not None and tr>=TRACK_MIN and vis>=OUT_VIS_MIN)
    rear = {}
    if stage in REAR_STAGES:
        rear = dict(behind_frames=int((nums('behind_m')>0).sum()),
                    rear_ok_frames=int((nums('rear_error_m')<=TRACK_RADIUS_M).sum()),
                    mean_range_error_m=float(expected.mean()),
                    mean_rear_error_m=float(nums('rear_error_m').mean()),
                    mean_view_error_m=float(nums('view_error_m').mean()),
                    mean_abs_yaw_error_deg=float(np.degrees(abs(nums('yaw_error_rad'))).mean()))
    return dict(**rear,seed=seed,steps=n,complete=bool(complete),passed=passed,plan=plan,
                outside_tunnel=int(free.sum()),planned_out=int((~inside).sum()),clear=int(clear.sum()),
                visible=int(view.sum()),tracked=int((valid&view).sum()),legacy=int(flag('valid').sum()),unobserved=plan-n,
                visibility=vis,tracking=tr,collision=bool(flag('collision').any()),
                out_of_bounds=bool(flag('outside').any()),altitude_fault=bool((~flag('altitude_allowed')).any()),
                occluded=int(occluded.sum()),occ_delta=float(delta[occluded].sum()),
                delta_total=float(delta.sum()),big_changes=int((delta>.20).sum()),
                geometric_steps=int(flag('geometric_reward_active').sum()),
                heading=float(np.degrees(route.yaw[0])%360),passages=passages)

def aggregate(files,stage='2R'):
    rows=[]
    for f in sorted(files):
        with f.open() as fp:
            for seed,values in itertools.groupby(csv.DictReader(fp),lambda r:int(r['seed'])):
                rows.append(episode(seed,list(values),stage))
    assert len({e['seed'] for e in rows})==len(rows)>0
    def total(k):return sum(e[k] for e in rows)
    events=[a for x in rows for a in x['passages']]
    delays=[a['delay'] for a in events if a['success']]
    reached=sum(a['reached'] for a in events)
    summary=dict(episodes=len(rows),passed=total('passed'),complete=total('complete'),
                 collisions=total('collision'),bounds=total('out_of_bounds'),altitude=total('altitude_fault'),
                 visible_frames=total('visible'),tracked_frames=total('tracked'),outside_frames=total('outside_tunnel'),
                 clear_frames=total('clear'),metric='camera_to_body_clear_v1',
                 tracking=ratio(total('tracked'),total('clear')),
                 visibility=ratio(total('visible'),total('clear')),
                 coverage=ratio(total('tracked'),total('clear')+total('unobserved')),
                 legacy=ratio(total('legacy'),total('plan')),
                 smooth_occ=ratio(total('occ_delta'),total('occluded')),
                 smooth_all=ratio(total('delta_total'),total('steps')-len(rows)),
                 jumps_per_episode=total('big_changes')/len(rows),
                 planned=len(events),exits=reached,regained=len(delays),
                 recovery=ratio(len(delays),reached),recovery_of_plan=ratio(len(delays),len(events)),
                 delay_s=mean(delays) if delays else None,
                 missing_tracking=sum(x['tracking'] is None for x in rows))
    if stage in REAR_STAGES:
        summary.update(metric=RANGE_METRIC,
                       behind_rate=ratio(total('behind_frames'),total('steps')),
                       rear_position_rate=ratio(total('rear_ok_frames'),total('steps')))
    return dict(summary=summary,episodes=rows)
