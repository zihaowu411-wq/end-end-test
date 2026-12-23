
from pathlib import Path
import hashlib,json,math,collections
import numpy as np
from environments.live_b_backend import BTrack
from geometry.local_broadphase import Cube
from overlap_survey import OverlapSurvey
from clearance_b import ClearanceField
from environments.stage_b_score import project

r=Path('reports')
out=r/'cityenviron-b-open-route-eight-site-1'
out.mkdir()
sd=r/'cityenviron-b-extended-clearance-survey-1'
survey=json.loads((sd/'report.json').read_text())
draft=json.loads((r/'cityenviron-b-route-paired-candidates-1'/'draft.json').read_text())
prior=json.loads((r/'cityenviron-b-preflight-manifest-draft-1'/'manifest.json').read_text())
passed=json.loads((r/'cityenviron-b-open-route-raised-probe-1'/'report.json').read_text())
passed_ids={v['id'] for v in passed['rows'] if v['passed']}
scout=json.loads((r/'cityenviron-b-geographic-scout-1'/'summary.json').read_text())
scouts={q['tile']:q for q in scout['tiles']}
base=[v for v in draft['routes'] if v['region']=='train' and v['tile']=='1-0']
offsets=[(dn,de) for dn in (-4.,-2.,0.,2.,4.) for de in (-4.,-2.,0.,2.,4.)]
proposed=[]
for j,v in enumerate(base):
    n,e,u=v['target_initial_neu_m']
    for k,(dn,de) in enumerate(offsets):
        proposed.append({**v,'id':f"{v['id']}-site{k}",'parent':v['id'],'scene_seed':320000000+100*j+k,'target_initial_neu_m':[n+dn,e+de,u]})
draft['routes']=proposed
membership={v['id']:k for k,l in prior['groups'].items() for v in l}
assert survey['complete'] and len(survey['cubes'])==176
geo_input={}
rows=[]
threshold=2.05
for tile in sorted({c['tile'] for c in survey['cubes']}):
    candidates=[x for x in draft['routes'] if x['tile']==tile and x['region'] in ('train','model_selection','independent_acceptance')]
    if not candidates:continue
    cubes=[]
    for item in survey['cubes']:
        if item['tile']!=tile:continue
        file=sd/item['name']
        geo_input[item['name']]=hashlib.sha256(file.read_bytes()).hexdigest()
        with np.load(file,allow_pickle=False) as a:
            cubes.append(Cube(tuple(map(float,a['center_eun'])),float(a['res_m'][0]),a['occ']))
    assert len(cubes)==16
    field=ClearanceField(cubes); geom=OverlapSurvey(cubes)
    pad=np.array([math.hypot(.25,.32),.15,math.hypot(.25,.32)])+field.h*.5
    for a in candidates:
        t=BTrack.from_draft({**a,'region':'train','target_initial_neu_m':[*a['target_initial_neu_m'][:2],a['target_initial_neu_m'][2]+.45]})
        follower=[t.ref_follower(k) for k in range(241)]
        target=[t.target(k) for k in range(241)]
        paths=np.array([[(z.east,z.up,z.north) for z in line] for line in (follower,target)])
        xyz=paths.reshape(-1,3)
        cn,ce=scouts[tile]['center_ne']
        ground=t.up-3.45
        if not ((xyz[:,0]>=ce-13.5).all() and (xyz[:,0]<=ce+13.5).all() and (xyz[:,2]>=cn-13.5).all() and (xyz[:,2]<=cn+13.5).all() and (xyz[:,1]>=ground+1.30).all() and (xyz[:,1]<=ground+4.70).all()):
            rows.append(dict(id=a['id'],stage_group=None,region=a['region'],tile=tile,pair_id=a['pair_id'],passed=False,reason='unchanged_bounds'))
            continue
        max_sample_motion=float(np.linalg.norm(np.diff(paths,axis=1),axis=2).max())
        limit=threshold+max_sample_motion
        nearest=np.full(len(xyz),limit)
        l=np.ceil((xyz-pad-limit-field.origin)/field.h-1e-9).astype(int)
        h=np.floor((xyz+pad+limit-field.origin)/field.h+1e-9).astype(int)
        for i,(lo,hi) in enumerate(zip(l,h)):
            if np.any(lo<0) or np.any(hi>=field.occ.shape):
                nearest[i]=-1;continue
            sel=tuple(slice(a,b+1) for a,b in zip(lo,hi))
            if not field.known[sel].all():
                nearest[i]=-1;continue
            ids=np.argwhere(field.occ[sel])
            if not len(ids):continue
            center=field.origin+field.h*(ids+lo)
            axis=np.maximum(np.abs(center-xyz[i])-pad,0.)
            nearest[i]=min(limit,np.sqrt(np.einsum('ij,ij->i',axis,axis)).min())
        bound=nearest.reshape(2,-1).min(axis=1)-max_sample_motion/2.
        los_ok=False; reason='insufficient_clearance'
        if np.all(bound>=threshold):
            los_ok=True; reason=None
            for f,q in zip(follower,target):
                try:
                    p=project(f,q)
                    if not p.inside_fov or geom.blocked_center_ray_broadphase(f,q):
                        los_ok=False;reason='projection_or_los';break
                except Exception as e:
                    if type(e).__name__!='UnknownCoverage': raise
                    los_ok=False;reason='coverage';break
        rows.append(dict(id=a['id'],stage_group=membership.get(a['id']),region=a['region'],tile=tile,pair_id=a['pair_id'],follower_lower_bound_m=float(bound[0]),target_lower_bound_m=float(bound[1]),passed=los_ok,reason=reason,candidate={**a,'target_initial_neu_m':[t.north,t.east,t.up],'terrain_datum_m':ground,'screening_only':True}))
    print(tile,len(candidates),sum(x['passed'] for x in rows if x['tile']==tile),flush=True)
groups={g:{'previous':len(l),'retained':sum(x['passed'] and x['stage_group']==g for x in rows)} for g,l in prior['groups'].items()}
counts={k:dict(collections.Counter(x['tile'] for x in rows if x['passed'] and x['region']==k)) for k in ('train','model_selection','independent_acceptance')}
result=dict(stage_b_ready=False,scope='offline native voxel screen, no policy/no held-out final test',clearance_floor_m=threshold,diagnostic_nominal_height_shift_m=.45,previous_groups=groups,region_pass_counts=counts,geometry_sha256=geo_input,rows=rows)
tmp=out/'result.partial'
tmp.write_text(json.dumps(result,indent=2));tmp.rename(out/'report.json')
print(groups,counts,flush=True)
