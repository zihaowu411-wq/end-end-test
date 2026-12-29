import json,hashlib,numpy as np
from pathlib import Path as P
from collections import Counter
from monitor import read
def main():
 result=P('results')
 meta=json.loads((result/'source.json').read_text())
 routes=[];s={}
 for name in ('ppo','dv6','dv7'):
  f=P('models')/(name+('.zip' if name=='ppo' else '.pt'))
  assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['archive'][name]['sha']
  r=[z for z,t in read(name+'-C-val')]
  assert len(r)==100 and sum(z['kind']=='lamp' for z in r)==50
  assert not any(x['clock_bad'] for x in r)
  rt=sorted((z['route'],z['seed'],z['kind'],z['bank'],z['focus']) for z in r)
  if routes: assert rt==routes
  routes=rt
  s[name]=dict(n=len(r),frames=sum(z['steps'] for z in r),drift=max(z['drift'] for z in r),attempts=sum(z['collision'] for z in r))
  for z in r:
   assert z['success']==bool(z['complete'] and z['etr']>=.95)
 print('audit',s)
 drows=[]
 for a in ['val','train']:
  for z,t in read('ppo-C-'+a):
   i=z['route']
   assert P(f'rgb/{a}-{i}.dat').stat().st_size==len(t)*3*224**2
   with np.load(f'features/{a}-{i}.npz') as d:
    assert d['replay_max']<.002 and len(d['y'])==len(t)//5
    for k in ['y','ppo','dv6','dv7','rppo','rdv']:assert np.isfinite(d[k]).all()
    drows.append((a,z['site'],len(t),len(d['y']),z['focus_hit'],float(d['replay_max'])))
   if a=='train':continue
   with np.load(f'counterfactual/{i}.npz') as d:
    assert not d['flags'].any() and d['images'].shape==(4,9,3,3,224,224)
    assert d['margin']>.5 and d['errors'].max()<.002
   with np.load(f'depth/{i}.npz') as d:
    assert (np.diff(d['stamp'])>0).all() and d['depth'].shape==(4,224,224)
   with np.load(f'attention/{i}.npz') as d:
    for name in ('ppo','dv6','dv7'):
     assert np.isfinite(d[name+'_act']).all() and d[name+'_act'].shape==(4,12,4)
 assert len(drows)==164
 details={}
 for a in ['train','val']:
  rr=[r for r in drows if r[0]==a]
  details[a]=dict(n=len(rr),sites=sorted(set(r[1] for r in rr)),images=sum(r[2] for r in rr),feature_rows=sum(r[3] for r in rr),focus_hit=sum(int(r[4]) for r in rr),max_abs_delta=max(r[5] for r in rr))
 assert not set(details['train']['sites'])&set(details['val']['sites'])
 print(details)
 assert len(list(P('paired').glob('*/*.npz')))==48
 for i in ['stage1','pair','sensitivity','paired-risk','probe-final','route-bootstrap']:
  json.loads((result/(i+'.json')).read_text())
 print('verified')
 (result/'audit.json').write_text(json.dumps(dict(phase1=s,phase2=details,paired=48,routes=routes),indent=1))
if __name__=='__main__':main()
