
from pathlib import Path
import collections,hashlib,json
r=Path('reports')
files=[r/x/'report.json' for x in ('cityenviron-b-open-route-redesign-candidate-1','cityenviron-b-open-route-eight-site-1')]
ds=[json.loads(f.read_text()) for f in files]
rows=[x for d in ds for x in d['rows'] if x['passed']]
assert len(rows)==len({x['id'] for x in rows})
def ordered(seq):
    return sorted(seq,key=lambda v:hashlib.sha256(('stage-b-half-v1.2-open-v1|'+v['id']).encode()).hexdigest())
def by_family(seq):
    groups=collections.defaultdict(list)
    for x in ordered(seq):groups[x['pair_id']].append(x)
    return groups
def pick(seq,n):
    g=by_family(seq)
    order=sorted(g,key=lambda k:hashlib.sha256(('balanced|'+k).encode()).hexdigest())
    out=[]
    while len(out)<n:
        start=len(out)
        for k in order:
            if len(out)>=n:break
            if g[k]:out.append(g[k].pop(0))
        assert len(out)>start
    return out
tiles=('0-4','1-0','1-2','2-0','2-4','4-0','3-2','3-4')
tp={t:[x for x in rows if x['region']=='train' and x['tile']==t] for t in tiles}
ct={t:min(16,len(tp[t])) for t in tiles}
while sum(ct.values())<128:
    eligible=[t for t in tiles if ct[t]<len(tp[t])]
    t=min(eligible,key=lambda t:(ct[t],t))
    ct[t]+=1
train=[x for t in tiles for x in pick(tp[t],ct[t])]
sel=[x for x in rows if x['region']=='model_selection']
keys=sorted(by_family(sel),key=lambda k:hashlib.sha256(('selection-split|'+k).encode()).hexdigest())
f1=set(keys[::2]);f2=set(keys[1::2])
assert not f1&f2
screen=pick([x for x in sel if x['pair_id'] in f1],16)
review=pick([x for x in sel if x['pair_id'] in f2],32)
test=[x for x in rows if x['region']=='independent_acceptance']
accept=[x for tile in ('0-1','0-3') for x in pick([v for v in test if v['tile']==tile],10)]
g=dict(train=train,model_screen=screen,model_review=review,independent_acceptance=accept)
flat=[x for seq in g.values() for x in seq]
assert len(flat)==196 and len({x['id'] for x in flat})==196
assert len({x['candidate']['scene_seed'] for x in flat})==196
assert len({(x['tile'],x['candidate']['parent'],tuple(x['candidate']['target_initial_neu_m'])) for x in flat})==196
assert not ({x['tile'] for x in train}&{x['tile'] for x in screen+review+accept})
assert not ({x['tile'] for x in screen+review}&{x['tile'] for x in accept})
assert all(min(x['target_lower_bound_m'],x['follower_lower_bound_m'])>=2.05 for x in flat)
for x in flat:
    q=x['candidate']
    assert q['duration_s']==12 and abs(q['target_initial_neu_m'][2]-q['terrain_datum_m']-3.45)<1e-8
    assert q['terrain_datum_m']+1.30<=q['target_initial_neu_m'][2]-q['vertical_amplitude_m']<=q['target_initial_neu_m'][2]+q['vertical_amplitude_m']<=q['terrain_datum_m']+4.70
o=dict(stage_b_ready=False,status='candidate ledger; native visual replay and trainer/archive qualification still required',half_budget=dict(B=256,C1_front=384,C1_tail=64,C2=256,C3=256,steps_per_round=2048),train_tiles=tiles,train_counts=ct,source_reports={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},geometry_sha256={k:v for d in ds for k,v in d['geometry_sha256'].items()},groups=g)
dst=r/'cityenviron-b-open-pilot-candidate-ledger-1'
dst.mkdir()
f=dst/'manifest.json'
f.write_text(json.dumps(o,indent=2,sort_keys=True))
(dst/'manifest.sha256').write_text(hashlib.sha256(f.read_bytes()).hexdigest()+'  manifest.json\n')
print(ct,{k:len(v) for k,v in g.items()},flush=True)
