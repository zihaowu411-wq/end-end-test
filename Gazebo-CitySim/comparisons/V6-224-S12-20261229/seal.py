import json,hashlib,sys,numpy as np
from pathlib import Path as P
root=P('results');read=lambda n:json.loads((root/(n+'.json')).read_text())
for k in ['probe-partial.json','pred-partial.npz']:
 f=root/k;out=P('logs')/k
 if f.exists() and not out.exists():f.rename(out)
a=read('audit');s=read('source');paired=read('pair')
for k in ['A','B']:
 for i,n,ok,names in paired['ppo'][k]['cases']:
  if not ok:
   z=np.load('paired/ppo-%s/%d.npz'%(k,i))['trace']
   print(k,i,round(float(z[-1,26]),3))
cube=dict(split='validation only',data='CitySim V6, native 224x224 RGB 90x90deg, 20Hz, 40s, 800 steps',source=s,audit=a,
 stage1=read('stage1'),paired=paired,
 probe=read('probe-final'),controls=read('robustness'),sensitivity=read('sensitivity'),paired_risk=read('paired-risk'),route_bootstrap=read('route-bootstrap'),
 protocol=dict(actions='Original policy deterministic, no update. PPO RGB LSTM. D-VAT native 3-frame input and flight model, separate body frame.',
success='No failure and >=760 visible frames in [1.5,2.5]m. Planned ETR, visibility and paper scores divide by 800. MAE on executed steps, equal route weighting.',
gap='Projected planar X3 chassis and rotors to designated box, yaw-only approximation for tilted vehicles. Contacts override to zero.',
pass_rule='Reference exit plane after reference clearance recovers 0.8m, position within 2m, including actual clearance above 0.3m. Proxy only.',
pair='Extra 8 routes per A/B and model. C from main validation. Selected first eight under RNG 36562. Commands in pair.py, not generic variants. B offset stored in counterfactual, no guarantee for unrelated objects.',
trace_columns='pre pursuer xyzyaw,pre target xyzyaw,action x4,post pursuer xyzyaw,post target xyzyaw,body xyz,visible,occluded,effective,gap,abs dz',
probe='Frozen shared PPO rollouts every 5 frames. Fit on sites 1/3/5, calibration site 7, evaluation sites 0/8. Ridge chosen only on calibration. Labels are geometric proxies. Risk predicts designated contact. AP average precision. Cut based on 95th percentile of calibration negatives.',
counterfactual='3 consecutive frames per intervention, previous recurrent history held. 99 PPO focus contacts, 4 horizons. Positions A removed, B shifted, C original. 1-s alarm rates indexed [1] and columns C A B texture repeat. Matched-area occlusion uses 16x16 patches.',
order='probe.mae target distance m, azimuth deg, elevation deg, nearest gap m. AP order 0.5 1 1.5 2s. sensitivity CF order removal relocate L/R near/far texture repeat. Robust controls are the matched-patch subset and the strict line of sight subset.'),
code_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [*P('.').glob('*.py'),P('v6/frozen224.py'),P('env.sh'),P('fast.sh')]})
(root/'final.json').write_text(json.dumps(cube,indent=2,allow_nan=False))
print('final sum',sum(t['frames'] for t in a['phase1'].values()))

