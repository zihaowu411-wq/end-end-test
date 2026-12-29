from geometry import *
from monitor import *
def phaseone():
 ref={r['i']:r for r in json.loads(P('results/reference.json').read_text())}
 bank=dict(np.load(BANK/'val.npz'))
 result={};rows=[]
 for m in ['ppo','dv6','dv7']:
  a=[]
  for z,t in read(m+'-C-val'):
   i=z['route'];params=bank['params'][i]
   assert z['bank']==hashlib.sha256((BANK/'val.npz').read_bytes()).hexdigest() and int(bank['seeds'][i])==z['seed']
   assert z['clock_bad']==0 and z['drift']<.03
   name,cen,half,corner=focus_box(z['site'],params)
   assert name==z['focus']
   # Nearest planar distance to designated obstruction; X3 with body and all four rotor discs.
   gap=gaps(t[:,12:16],cen,half)
   z['clearance']=0. if z['focus_hit'] else float(gap.min())
   tc=ref[i]['t_clear']+1
   target,p,window=route(int(params[0]),*params[1:])
   # Crossing a plane normal to the safe reference's exit, with >=0.8 m recovery in its reference gap.
   axis=p[tc+3,:2]-p[tc,:2];axis/=np.linalg.norm(axis)
   pos=t[:,12:14];ix=np.arange(len(pos))+1
   after=(ix>=ref[i]['t_min']-20)&(np.sum((pos-p[tc,:2])*axis,1)>=0)&(np.linalg.norm(pos-p[tc,:2],axis=1)<2)&(gap>.3)
   if not z['complete']:after[-1]=False
   z['passed']=bool(after.any())
   z['passed_track']=bool(np.any(after&(t[:,25]==1)))
   z['category']='obstacle' if z['focus_hit'] else ('other_contact' if z['collision'] else ('boundary' if z['boundary'] else ('distance' if z['distance_event'] else ('success' if z['success'] else 'tracking'))))
   z['lastVis']=float(t[-1,23]);z['lastDistance']=float(t[-1,26])
   a.append(z)
  assert len(a)==100 and sorted(r['route'] for r in a)==sorted(ids())
  rows+=a
  report={}
  for kind in ['all','lamp','building','focus_contacts']:
   rec=[z for z in a if kind=='all' or z['kind']==kind or kind=='focus_contacts' and z['focus_hit']]
   report[kind]=summarize(rec)
   report[kind]['exclusive']=dict(Counter(r['category'] for r in rec))
   report[kind]['passed_track']=sum(x['passed_track'] for x in rec)
   report[kind]['double']=sum(x['boundary'] and x['collision'] for x in rec)
  result[m]=report
  print(m,report['all'])
  print('groups',[(r,report[r]['exclusive'],report[r]['passed']) for r in ['lamp','building']])
 for z in rows:
  for key in ['band','lastEffective']: 
   if key in z:z[key]=bool(z[key])
 P('results/stage1.json').write_text(json.dumps(result,indent=1))
 P('results/stage1-routes.json').write_text(json.dumps(rows,indent=1))
def paired():
 out={}
 for m in ['ppo','dv6','dv7']:
  out[m]={}
  for tag in ['A','B','C']:
   ds=[]
   for i in ids()[:8]:
    path=P(f'paired/{m}-{tag}/{i}.npz' if tag!='C' else f'results/{m}-C-val/{i}.npz')
    if not path.exists():continue
    f=np.load(path);x=json.loads(str(f['summary']))
    assert np.max(abs(f['tim']-[50000000,50000000,0]))<=8 and x['drift']<.03
    assert x['variant']==tag and x['model']==m
    ds.append(x)
   if ds:
    out[m][tag]=dict(n=len(ds),success=sum(z['success'] for z in ds),safe=sum(z['complete'] for z in ds),focus=sum(z['focus_hit'] for z in ds),collision=sum(z['collision'] for z in ds),out=sum(z['boundary'] for z in ds),etr=np.mean([z['etr'] for z in ds]),cases=[(z['route'],z['steps'],z['success'],z['labels']) for z in ds])
    print(m,tag,list(out[m][tag].values())[:-1])
 if sum(d['n'] for s in out.values() for d in s.values())==72:P('results/pair.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
 import hashlib
 if len(sys.argv)==1:phaseone()
 else:paired()
