"""Relate failures to first missed frame, distinguish direct failures from prior loss."""
import csv,sys,itertools,json,math
from pathlib import Path
from collections import Counter
import numpy as np
import verify_eval as v
by_seed={e['seed']:e for e in v.episodes}
events={(e['seed'],e['order']):e for e in v.events}
special=[]
for path in v.paths:
 if not path.is_file():continue
 with path.open() as fp:
  for s,it in itertools.groupby(csv.DictReader(fp),lambda x:x['seed']):
   seed=int(s)
   if seed not in by_seed:continue
   e=by_seed[seed]
   rows=list(it)
   assert len(rows)==e['n']
   def val(k):return np.array([float(x[k]) for x in rows])
   def flag(k):return np.array([x[k]=='True' for x in rows])
   d=val('distance')
   clear=flag('clear_los')
   tracked=flag('tracked_los')
   inview=flag('reward_in_fov')
   x,y=val('target_x')-val('x'),val('target_y')-val('y')
   z=val('target_z')+.095-(val('z')-.22)
   h=val('yaw')
   ang=math.radians(55)
   forward=x*np.cos(h)+y*np.sin(h)
   left=y*np.cos(h)-x*np.sin(h)
   depth=forward*np.cos(ang)-z*np.sin(ang)
   u=-left/depth/np.tan(.61)
   w=(forward*np.sin(ang)+z*np.cos(ang))/depth/np.tan(.61)*16/9
   assert np.all(((depth>0)&(abs(u)<=1)&(abs(w)<=1))==inview)
   miss=np.flatnonzero(clear&~tracked)
   idx=int(miss[0]) if len(miss) else None
   e['first_miss_tunnel']='other' if len(miss) else None
   e['first_miss_type']=('FOV' if not inview[idx] else 'distance' if abs(d[idx]-2.8877233040779187)>.7 else 'failure') if len(miss) else None
   e['first_miss_distance_m']=d[idx] if idx!=None else None
   e['first_miss_side']=('left' if u[idx]<-1 else 'right' if u[idx]>1 else 'vertical' if not inview[idx] else 'within') if idx!=None else None
   e['tunnel_deg']=None
   e['drone_yaw_change_deg']=None
   for i,t in enumerate(v.routes[s]):
    start,end=t['start'],t['end']
    a=events[(seed,i+1)]
    prior=tracked[max(start-20,0):start]
    a['prior_valid']=bool(len(prior)>0 and np.any(prior))
    a['side_entry_ok']=bool(len(prior)>0 and np.any(prior) and not np.any((clear&~tracked)[max(start-20,0):start]))
    a['clear_u']=None;a['clear_v']=None
    if a['first_clear_delay']!=None:
     j=end+int(round(a['first_clear_delay']*20))
     a['clear_u']=float(u[j])
     a['clear_v']=float(w[j])
    if idx!=None and start<=idx<end+40:
     e['first_miss_tunnel']=t['group']
     e['tunnel_deg']=t['deg']
     e['drone_yaw_change_deg']=a['uav_delta_deg']
   if not e['passed']:special.append(e)
print('First deficit, failed episodes:',Counter(e['first_miss_tunnel'] for e in special),Counter(e['first_miss_type'] for e in special))
for name,sel in [('90-left',lambda a:a['group']=='90-left'),('90-right',lambda a:a['group']=='90-right'),('all 60+ left',lambda a:a['portal']==2 and a['dir']=='left'),('all 60+ right',lambda a:a['portal']==2 and a['dir']=='right'),('S',lambda a:a['group']=='s'),('any',lambda a:True)]:
 xs=[a for a in events.values() if sel(a) and a['side_entry_ok']]
 print(name,'clean entry',sum(a['recovered'] for a in xs),'of',len(xs),'first valid',sum(a['first_valid']==True for a in xs),'tags',Counter((a['dir'],a['m']) for a in xs if not a['recovered']))
if v.ready:
 for name,rows in [('passage_detail',list(events.values())),('episode_detail',list(by_seed.values()))]:
  with (v.out/(name+'.csv')).open('w',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
