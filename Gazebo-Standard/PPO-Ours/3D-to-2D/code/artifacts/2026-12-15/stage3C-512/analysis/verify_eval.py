from pathlib import Path
import csv,json,sys,time,itertools,hashlib
from statistics import mean,median
from collections import Counter
import numpy as np
here=Path(__file__).resolve().parent
out=here/'holdout'
routes=json.loads((here/'routes.json').read_text())
plan=dict(model=str(here/'best.zip'))
if (here/'selection.json').is_file():plan['hash']=json.loads((here/'selection.json').read_text())['sha256']
ready=(out/'summary.json').exists()
episodes=[]
events=[]
errors=[]
if ready:
 doc=json.loads((out/'summary.json').read_text())
 assert doc['sha256']==plan['hash']==hashlib.sha256(Path(plan['model']).read_bytes()).hexdigest()
 assert doc['stage']=='3C-rgb'
 official={e['seed']:e for e in doc['episodes']}
 paths=list(map(Path,doc['files']))
else:
 # During execution use only the latest attempt for a batch.
 paths=list({q.name.split('-')[1]:q/'trace.csv' for q in sorted(out.glob('batch*-try?')) if q.is_dir()}.values())
raw=0
def nz(a):return int(np.count_nonzero(a))
def avg(a):return round(float(np.mean(a)),5) if len(a) else None
def rate(num,den):return num/den if den else None
for path in paths:
 if not path.exists() or path.stat().st_size<1000:continue
 cfg=json.loads((path.parent/'config.json').read_text())
 assert cfg['stage']=='3C-rgb' and cfg['mode']=='evaluate' and cfg['model']==plan['model'] and cfg['episode_seconds']==100
 assert cfg['track_min']==.99 and cfg['visibility_min']==.96 and cfg['range_tolerance_m']==.7
 with path.open() as fp:
  for s,chunk in itertools.groupby(csv.DictReader((l for l in fp if l.endswith("\n"))),lambda r:r['seed']):
   rows=list(chunk)
   if not rows or rows[-1]['smooth_penalty'] is None:rows=rows[:-1]
   n=len(rows)
   raw+=n
   if not n or (n<2000 and rows[-1]['failed']!='True'): continue
   assert n<=2000 and s in routes
   seed=int(s)
   def vals(k):return np.array([float(r[k]) for r in rows])
   def flag(k):return np.array([r[k]=='True' for r in rows])
   assert np.all(np.diff(vals('image_stamp_ns'))>0)
   np.testing.assert_allclose(vals('time'),np.arange(1,n+1)/20,atol=1e-6)
   d=np.hypot(vals('x')-vals('target_x'),vals('y')-vals('target_y'))
   err=np.abs(d-cfg['desired_range_m'])
   np.testing.assert_allclose(err,vals('tracking_error_m'),atol=1e-6)
   clear,fr,failed,inside=map(flag,['clear_los','reward_in_fov','failed','target_in_tunnel'])
   seen=clear&fr
   ok=(err<=.7)&fr&~failed
   track=clear&ok
   assert np.array_equal(track,flag('tracked_los')) and np.array_equal(seen,flag('visible_los'))
   bad=clear&~track
   complete=n==2000 and not failed.any()
   vis=rate(nz(seen),nz(clear))
   tr=rate(nz(track),nz(clear))
   passed=bool(complete and tr!=None and tr>=.99 and vis>=.96)
   if ready:
    oe=official[seed]
    assert oe['passed']==passed and oe['tracked']==nz(track) and oe['clear']==nz(clear)
   acks=[]
   group=routes[s]
   prior=None
   post=np.zeros(n,dtype=bool)
   for i,t in enumerate(group):
    start,end=t['start'],t['end']
    following=group[i+1]['start'] if i+1<len(group) else 2000
    assert following-end>=40
    reached=n>end
    hidden=np.arange(start,min(n,end))
    hidden=hidden[~clear[hidden]]
    good=(~inside&track)
    j=next((k for k in range(end,min(end+40,n)-4) if good[k:k+5].all()),None)
    delay=(j-end)/20 if j!=None else None
    if ready:
     ev=next(q for q in oe['passages'] if q['portal']==t['portal'])
     assert ev['success']==(j!=None) and ev['delay']==delay and ev['reached']==reached
    free=np.flatnonzero(clear[end:following])+end
    k=int(free[0]) if len(free) else None
    if k!=None:post[k:min(k+20,following)]=True
    if reached:assert np.all(inside[start:end]) and not inside[end]
    def delta(key):
     return float(np.rad2deg(np.unwrap(vals(key)[start:end+1])[-1]-vals(key)[start])) if reached else None
    a=dict(seed=seed,order=i+1,**t,episode_pass=passed,reached=reached,recovered=j!=None,delay=delay,
      first_clear_delay=None if k==None else (k-end)/20,first_valid=None if k==None else bool(track[k]),
      first_seen=None if k==None else bool(seen[k]),first_distance_m=None if k==None else d[k],
      entrance_valid=bool(track[start-1]) if start<=n else None,
      inside_blocked_n=len(hidden),inside_ok=nz(ok[hidden]),blocked_mean_error=avg(err[hidden]),
      car_delta_deg=delta('target_yaw'),uav_delta_deg=delta('yaw'),
      invalid_2s=nz(bad[end:end+40]),unseen_2s=nz(clear[end:end+40]&~fr[end:end+40]),
      short_2s=nz((seen&(d<cfg['desired_range_m']-.7))[end:end+40]),
      long_2s=nz((seen&(d>cfg['desired_range_m']+.7))[end:end+40]))
    events.append(a)
    acks.append(j!=None)
   e=dict(seed=seed,passed=passed,complete=bool(complete),n=n,bounds=bool(flag("outside").any()),collision=bool(flag("collision").any()),altitude=bool((~flag("altitude_allowed")).any()),clear=nz(clear),visible=nz(seen),tracked=nz(track),visibility=vis,tracking=tr,
    failed_frames=nz(bad),off_camera=nz(clear&~fr),distance_out=nz(seen&(err>.7)),too_close=nz(seen&(d<cfg['desired_range_m']-.7)),too_far=nz(seen&(d>cfg['desired_range_m']+.7)),
    post1s_fail=nz(post&bad),blocked=nz(~clear),good_blocked=nz(~clear&ok),avg_m=avg(d),avg_err_m=avg(err),peak_err_m=float(err.max()),crossings=len(group),regained=sum(acks),
    first_bad_s=(int(np.flatnonzero(bad)[0])+1)/20 if bad.any() else None)
   episodes.append(e)
def total(xs,k):return sum(x[k] for x in xs)
def mu(xs,k):return avg([x[k] for x in xs if x[k]!=None])
def groupstat(xs):
 return dict(n=len(xs),reached=total(xs,'reached'),regained=total(xs,'recovered'),first_valid=sum(x['first_valid']==True for x in xs),
   first_seen=sum(x['first_seen']==True for x in xs),mean_delay=mu(xs,'delay'),mean_clear=mu(xs,'first_clear_delay'),
   distance_m=mu(xs,'first_distance_m'),avg_blocked_error=mu(xs,'blocked_mean_error'),inside_ok_rate=rate(total(xs,'inside_ok'),total(xs,'inside_blocked_n')),
   mean_car=mu(xs,'car_delta_deg'),mean_uav=mu(xs,'uav_delta_deg'),bad_2s=total(xs,'invalid_2s'),off_2s=total(xs,'unseen_2s'),short_2s=total(xs,'short_2s'),far_2s=total(xs,'long_2s'),
   exits_with_error=sum(x['invalid_2s']>0 for x in xs),n_fail_ep=sum(not x['episode_pass'] for x in xs))
print(time.strftime('%T'),'checked',raw,len(episodes),'episodes','final',ready)
if not episodes:sys.exit(0)
assert len(episodes)==len(set(e['seed'] for e in episodes))
stats={k:total(episodes,k) for k in ['n','passed','complete','clear','visible','tracked','failed_frames','off_camera','distance_out','too_close','too_far','post1s_fail','blocked','good_blocked','crossings','regained']}
stats.update(visibility=rate(stats['visible'],stats['clear']),tracking=rate(stats['tracked'],stats['clear']),distance=mu(episodes,'avg_m'),distance_err=mu(episodes,'avg_err_m'))
print(stats)
groups={name:groupstat([x for x in events if x['group']==name]) for name in ['line','normal','sharp','90-left','90-right','s']}
groups['all']=groupstat(events)
by_count={str(i):[sum(int(e['passed']) for e in episodes if e['crossings']==i),sum(e['crossings']==i for e in episodes)] for i in (2,3,4)}
print('by crossings',by_count)
for k,g in groups.items():print(k,*(g[c] for c in ['n','regained','first_valid','mean_delay','bad_2s','exits_with_error','mean_uav']))
if ready:
 assert len(episodes)==100 and sorted(e['seed'] for e in episodes)==list(range(48000,48100)) and len(events)==sum(len(routes[str(i)]) for i in range(48000,48100))
 assert doc['summary']['passed']==stats['passed'] and doc['summary']['regained']==stats['regained']
 for label,records in [('passages',events),('episodes',episodes)]:
  with (out/(label+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
 (out/'analysis.json').write_text(json.dumps(dict(independent_check=stats,by_tunnel=groups,by_count=by_count,official=doc['summary'],failed=[e['seed'] for e in episodes if not e['passed']]),indent=2))
