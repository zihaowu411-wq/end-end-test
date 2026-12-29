import numpy as np,json,sys
from pathlib import Path as P
from collections import Counter
def read(d):
 for f in sorted(P('results',d).glob('*.npz')):
  with np.load(f) as a:
   t=a['trace']; x=json.loads(str(a['summary']));tim=a['tim']
  assert len(t)==x['steps']
  x['clock_bad']=int(np.any(abs(tim-[50000000,50000000,0])>8,axis=1).sum())
  if x['collision']:
   for n in [10,20,30,40,60]:x['eff'+str(n)]=t[-n-1:-1,25].mean()
   x.update(lastVis=t[-1,23],lastDistance=t[-1,26],band=1.5<=t[-1,26]<=2.5,lastEffective=t[-1,23] and (1.5<=t[-1,26]<=2.5),contact=jround(t[-1,25],3))
  yield x,t
def jround(v,n=4):return round(float(v),n)
def summarize(a):
 c=[z for z in a if z['collision']]
 mean=lambda b,k:jround(np.mean([z[k] for z in b])) if b else None
 u={k:sum(int(z[k]) for z in a) for k in ['success','complete','collision','focus_hit','boundary','distance_event','clock_bad']}
 u.update({k:mean(a,k) for k in ['etr','visible','mae','height']})
 u.update(n=len(a),time=jround(mean(a,'steps')*.05),dvat=np.mean([z['scores'] for z in a],0).round(4).tolist(),hit_time=jround(mean(c,'steps')*.05) if c else None)
 u.update({k:mean(c,k) for k in ['eff10','eff20','eff30','eff40','lastVis','band','lastEffective','lastDistance']})
 if 'passed' in a[0]:
  u.update(passed=sum(int(z['passed']) for z in a),min_clearance_mean=mean(a,'clearance'),min_clearance_min=min(z['clearance'] for z in a),max_drift=max(z['drift'] for z in a))
 return u
if __name__=='__main__':
 for d in sorted(P('results').glob('*-C-val')):
  a=[x for x,t in read(d.name)]
  if a:
   print(d.name,summarize(a))
   print(Counter((z['kind'],z['collision'],z['success']) for z in a))

