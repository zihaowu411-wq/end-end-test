import json,os,hashlib,csv
from pathlib import Path
job=Path(os.environ['JOB'])
archive=Path(os.environ['ARCH'])
a=json.loads((archive/'holdout/summary.json').read_text())
b=json.loads((job/'eval/summary.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert a['sha256']==sha(archive/'best.zip')
assert b['sha256']==sha(job/'train/final.zip')
assert sha(os.environ['BASE3B'] and Path(os.environ['BASE3B']))==json.loads((archive/'parent.json').read_text())["sha256"]
seeds=list(range(48000,48016))
def get(report,which):
 rows={e["seed"]:e for e in report['episodes'] if e['seed'] in seeds}
 assert sorted(rows)==seeds
 trace=json.loads((job/(which+'-audit.json')).read_text())
 for i,e in rows.items():
  v=trace[str(i)]
  assert v['frames']==e['steps'] and v['clear']==e['clear'] and v['tracked']==e['tracked']
  e.update(**{k:v[k] for k in ('lost_s','in_s','back_s','outside')})
 return rows
def summary(rows):
 r=list(rows.values())
 total=lambda k:sum(e[k] for e in r)
 evt=[q for e in r for q in e['passages']]
 return dict(n=len(rows),passed=total('passed'),complete=total('complete'),track=total('tracked')/total('clear'),
   visible=total('visible')/total('clear'),tracked_frames=total('tracked'),clear_frames=total('clear'),
   collision=total('collision'),bounds=total('out_of_bounds'),height_fail=total('altitude_fault'),
   planned=len(evt),exits=sum(q["reached"] for q in evt),regained=sum(q['success'] for q in evt),
   lost=sum(e['lost_s']!=None for e in r),reentered=sum(e['in_s']!=None for e in r),
   recovered=sum(e['back_s']!=None for e in r),offscreen_frames=total('outside'),
   missed_steps=sum(e['plan']-e['steps'] for e in r),full_coverage=total("tracked")/(total("clear")+total("unobserved")))
base=get(a,"old")
pilot=get(b,"new")
for s in seeds:
 def plan(e):return [(p['portal'],p['kind'],p['enter'],p['exit']) for p in e['passages']]
 assert plan(base[s])==plan(pilot[s])
report=dict(seeds=seeds,old=summary(base),new=summary(pilot),
 improved=[i for i in seeds if not base[i]['passed'] and pilot[i]['passed']],
 regressed=[i for i in seeds if base[i]['passed'] and not pilot[i]['passed']])
print(json.dumps(report,indent=2))
(job/"paired.json").write_text(json.dumps(report,indent=2))
with (job/"paired.csv").open("w") as f:
 keys=['passed','steps','tracking','visibility','out_of_bounds','lost_s','in_s','back_s','outside']
 writer=csv.writer(f)
 writer.writerow(['seed']+[h+k for h in ('old_','new_') for k in keys])
 for s in seeds:writer.writerow([s]+[d[s][k] for d in (base,pilot) for k in keys])

