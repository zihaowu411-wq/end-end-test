import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

out=Path(sys.argv[1])
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
path=Path('/root/autodl-tmp/repos/end-end-test/artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2/round-173.zip')
reference='round-173'
models={reference:path}
models.update({f'{lr}-plus-{r:02d}':out/f'lr-{lr}'/f'post-round-{r:02d}.zip'
               for r in (8,16,24,32) for lr in ('1e-4','5e-5')})
panel=json.loads((out/'evaluation-panels.json').read_text())
scenes={s['seed']:s for s in panel['screening']}
histories={}
for seed in panel['capture']:
    p,=out.glob(f'screening/round-173/part-??/rgb-{seed}.npy')
    frames=np.load(p,mmap_mode='r')
    s=scenes[seed]
    e=s['obstacles'][0]
    gate=[]
    for row in csv.DictReader((p.parent/'trace.csv').open()):
        t=float(row['time'])
        if int(row['seed'])!=seed or not e['time_s']-8<=t<=e['time_s']+4: continue
        x,y=float(row['x']),float(row['y'])
        along=(x-e['center'][0])*e['cos']+(y-e['center'][1])*e['sin']
        gate.append((abs(along+3),t))
    _,t0=min(gate)
    lo=max(0,int(round((t0-3)/.05)))
    hi=min(len(frames),int(round(t0/.05))+1)
    assert hi>lo
    histories[seed]=(frames,s['route'],e['side'],lo,hi)
base={}
result={}
for label,path in models.items():
    model=RecurrentPPO.load(path,device='cpu')
    for seed,(frames,route,side,lo,hi) in histories.items():
        actions=[]
        hidden=None
        start=np.ones(1,dtype=bool)
        for i,frame in enumerate(frames[:hi]):
            action,hidden=model.predict(frame.copy(),state=hidden,episode_start=start,deterministic=True)
            start[:]=False
            if i>=lo: actions.append(action.copy())
        a=np.asarray(actions)[:,:2]*[.75,1.]
        a[:,0]+=.75
        if label==reference: base[seed]=a.copy()
        diff=a-base[seed]
        result.setdefault(label,{})[str(seed)]=dict(route=route,side='left' if side==1 else 'right',
            from_s=lo*.05,to_s=(hi-1)*.05,means=dict(forward_mps=float(a[:,0].mean()),lateral_mps=float(a[:,1].mean())),
            paired_delta_means=dict(forward_mps=float(diff[:,0].mean()),lateral_mps=float(diff[:,1].mean())),
            paired_vector_rms_mps=float(np.sqrt(np.mean(np.sum(diff**2,axis=1)))))
    print(label,result[label],flush=True)
(out/'c2-reference-action-comparison.json').write_text(json.dumps(result,indent=2)+'\n')

