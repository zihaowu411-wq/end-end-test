import os,hashlib,json,shutil,difflib
from pathlib import Path
G=Path(os.environ['G'])
assert Path.cwd()==G==Path.cwd().resolve() and G.name.startswith('V5-B-G256-HV-224-F90-P8-0000-0512-')
D=G/'upstream/base'
E=G/'upstream/resume'
M=G/'upstream/meta'
B=G/'restore'
netpath=Path('gazebo/gazebo-occlusion-one-pillar/visual-tracking/train.py')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sub(s,x,y,amount=1):
    assert s.count(x)==amount,(x,s.count(x))
    return s.replace(x,y)
orig_manifest={Path(v):k for k,v in (q.split('  ',1) for q in (M/'code.sha256').read_text().splitlines())}

def isolated_city_module():
    src=(B/'gazebo/cityb.py').read_text()
    assert hashlib.sha256(src.encode()).hexdigest()==orig_manifest[Path('gazebo/cityb.py')]
    assert src.count('from dvat.environment import OfficialTracking')==1
    out=src.replace('from dvat.environment import OfficialTracking\n','')
    out=out[:out.index('class CityDvat(')]+out[out.index('if __name__=='): ]
    return out
import sys
mode=sys.argv[1]
assert mode in ('base','build','verify')
if mode=='base':
    assert not (G/'results/training').exists()
    assert sha(M/'code.sha256')==read(M/'RUN_ID.json')['code_manifest_sha256']
    for rel,h in orig_manifest.items():
     assert not rel.is_absolute() and '..' not in rel.parts
     src=D/rel
     if not src.exists():src=B/str(rel).replace('v5/scenes/','datasets/V5/')
     assert src.is_file() and not src.is_symlink() and sha(src)==h,rel
     dest=G/rel
     dest.parent.mkdir(exist_ok=True,parents=True)
     if not dest.exists():shutil.copyfile(src,dest)
     assert sha(dest)==h,rel
    (G/'gazebo/cityb.py').write_text(isolated_city_module())
    diff=difflib.unified_diff((B/'gazebo/cityb.py').read_text().splitlines(True),isolated_city_module().splitlines(True),'a/gazebo/cityb.py','b/gazebo/cityb.py')
    (G/'provenance/ppo-only.diff').write_text(''.join(diff))
    print('INPUTS_VERIFIED',len(orig_manifest))
    assert not list(G.rglob('*.zip'))
    write(G/'provenance/source.json',dict(repo="https://github.com/zihaowu411-wq/end-end-test",commit="833a8b89adb1452d44516a89398db300bbccaba4",base="Gazebo-CitySim/PPO-Ours/B-V5-40s-D256-HV/01-from-zero",screen="03-resume-1024",manifest_checked=len(orig_manifest),assets="Isolated CitySim files checked against GitHub hashes",parent_checkpoint=None,encoder_reference="V5-B-F256-HV-224-F90-P8-0000-0512-20261226-142853-lBWj0GtZ"))
    
    sys.exit(0)
if mode=='verify':
    p=G/'smoke/verified.json'
    assert (G/'logs/smoke.exit').read_text().strip()=='0' and p.exists()
    assert read(p)['params']==1753549 and read(p)['save_reload']
    assert read(p)['spatial_attention']==read(G/'provenance/expected-config.json')['spatial_attention']
    assert read(p)['camera']['hfov_deg']==90 and read(p)['obs']==[3,224,224]
    assert (G/'logs/cuda-check.exit').read_text().strip()=='0'
    assert not list(G.rglob('*.zip')) and not (G/'results/training').exists()
    files=[p for p in G.rglob('*') if p.is_file() and p.relative_to(G).parts[0] not in ('results','smoke','logs','upstream')]
    files.extend([G/'results/banks.json',G/'smoke/verified.json'])
    for p in files:
        if p.suffix=='.py': compile(p.read_bytes(),str(p),'exec')
    with open('logs/code.sha256','w') as fp:
        for p in sorted(files):print(sha(p)+'  '+str(p.relative_to(G)),file=fp)
    print('FILES',len(files),'HASH',sha(Path('logs/code.sha256')))
    sys.exit(0)
block="""class MultiScaleFollowingCNN(BaseFeaturesExtractor):
    \"\"\"F: fuse second- and third-stage visual features before the LSTMs.\"\"\"

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        assert observation_space.shape == (3, 224, 224)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2), nn.ReLU(),
        )
        self.shallow = nn.Sequential(
            nn.Conv2d(24, 8, kernel_size=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(),
        )
        self.deep = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(),
        )
        self.fusion = nn.Sequential(nn.Linear((8 + 32) * 8 * 8, features_dim), nn.ReLU())

    def forward(self, observation):
        shared = self.stem(observation)
        flat = torch.cat((self.shallow(shared), self.deep(shared)), dim=1)
        return self.fusion(flat)


"""
block+="SPATIAL_G_CONFIG = dict(branches=['shallow','deep'], position='after_relu_before_pool', reduce=['mean','max'], kernel=7, padding=3, bias=False, gate='sigmoid', shared=False)\n\n\n"
block+="class SpatialAttention(nn.Module):\n    \"\"\"Generate one spatial mask from channel mean and maximum.\"\"\"\n    def __init__(self):\n        super().__init__()\n        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)\n\n    def mask(self, x):\n        mean = x.mean(dim=1, keepdim=True)\n        peak = x.max(dim=1, keepdim=True).values\n        return torch.sigmoid(self.conv(torch.cat((mean, peak), dim=1)))\n\n    def forward(self, x):\n        return x * self.mask(x)\n\n\nclass SpatialMultiScaleFollowingCNN(MultiScaleFollowingCNN):\n    \"\"\"G uses independent spatial attention in each F branch, before pooling.\"\"\"\n    def __init__(self, observation_space, features_dim=256):\n        super().__init__(observation_space, features_dim)\n        self.shallow.insert(2, SpatialAttention())\n        self.deep.insert(2, SpatialAttention())\n\n\n"
assert not Path('results/training').exists()
p=D/netpath
netpath.write_text(sub(p.read_text(),'class FollowingState(',block+'class FollowingState('))
s=(D/'train40.py').read_text()
s=sub(s,'V5 40 s','V5 G256 spatial multiscale 40 s')
s=sub(s,'train.FollowingCNN','train.SpatialMultiScaleFollowingCNN')
s=sub(s,'1622081','1753549',2)
s=sub(s,'features_extractor.network[8]','features_extractor.fusion[0]',3)
s=sub(s,'in_features==2048','in_features==2560')
s=sub(s,'(256,2048)','(256,2560)')
s=sub(s,"network='CNN+LSTM+Actor+Critic'","network='G256-SpatialMultiScaleCNN+LSTM+Actor+Critic'")
s=sub(s,'config.update(output=str(D)',"config.update(visual_encoder='SpatialMultiScaleFollowingCNN',spatial_attention=train.SPATIAL_G_CONFIG,branch_dims=[512,2048],fusion_in=2560,output=str(D)")
s=sub(s,"   print('FIRST_UPDATE_VERIFIED'", """   for branch in ('shallow','deep'):
    key='features_extractor.'+branch+'.0.weight'
    now=self.policy.state_dict()[key].detach().cpu()
    assert torch.isfinite(now).all() and not torch.equal(now,before[key])
    print('G_BRANCH_UPDATED',branch,(now-before[key]).abs().max().item(),flush=True)
    att='features_extractor.'+branch+'.2.conv.weight'
    updated=self.policy.state_dict()[att].detach().cpu()
    assert torch.isfinite(updated).all() and not torch.equal(updated,before[att])
    print('G_ATTENTION_UPDATED',branch,(updated-before[att]).abs().max().item(),flush=True)
   print('FIRST_UPDATE_VERIFIED'""")
s=sub(s,"  net=model.policy","""  net=model.policy
  enc=net.features_extractor
  assert type(enc) is train.SpatialMultiScaleFollowingCNN
  assert enc.shallow[2] is not enc.deep[2]
  for path in (enc.shallow,enc.deep):
   assert isinstance(path[2],train.SpatialAttention)
   assert path[2].conv.weight.shape==(1,2,7,7)
   assert path[3].output_size==(8,8)""")
Path('train40.py').write_text(s)
for path in (netpath,Path('train40.py')):
    compile(path.read_text(),str(path),'exec')
print('G_CODE',len(s),sha(netpath),sha(Path('train40.py')))

s=(D/'smoke.py').read_text()
s=sub(s,'train.FollowingCNN','train.SpatialMultiScaleFollowingCNN')
s=sub(s,'1622081','1753549')
s=sub(s,'features_extractor.network[8].in_features==2048','features_extractor.fusion[0].in_features==2560')
s=sub(s,'f=pi.features_extractor.network','f=pi.features_extractor')
s=sub(s,'   assert tuple(f[:7](im).shape)==(1,32,8,8) and tuple(f(im).shape)==(1,256)',"""   base=f.stem(im)
   assert tuple(base.shape)==(1,24,54,54)
   assert tuple(f.shallow[0](base).shape)==(1,8,54,54)
   assert tuple(f.deep[0](base).shape)==(1,32,26,26)
   assert f.shallow[2] is not f.deep[2]
   for branch,size in [(f.shallow,54),(f.deep,26)]:
    assert type(branch[2]) is train.SpatialAttention and branch[3].output_size==(8,8)
    x=branch[:2](base)
    mask=branch[2].mask(x)
    assert tuple(mask.shape)==(1,1,size,size)
    assert torch.isfinite(mask).all() and mask.min()>=0 and mask.max()<=1 and mask.std()>0
    assert torch.allclose(branch[2](x),x*mask,atol=1e-6)
    print('G_ATTENTION_MASK',size,float(mask.min()),float(mask.max()),flush=True)
   shallow,deep=f.shallow(base),f.deep(base)
   assert (tuple(shallow.shape),tuple(deep.shape))==((1,512),(1,2048))
   assert shallow.abs().max()>0 and deep.abs().max()>0
   assert tuple(f(im).shape)==(1,256) and torch.equal(f(im),f.fusion(torch.cat((shallow,deep),1)))
   print('G_SHAPES_VERIFIED',base.shape,shallow.shape,deep.shape,f(im).shape)
  sample=torch.as_tensor(obs.copy(),device='cuda').unsqueeze(0).float()/255.
  pi.zero_grad(set_to_none=True)
  f(sample).square().mean().backward()
  for part in (f.shallow,f.deep):
   grad=part[2].conv.weight.grad
   assert grad is not None and torch.isfinite(grad).all() and grad.abs().max()>0
   print('G_GRADIENT_OK',float(grad.norm()),flush=True)
  pi.zero_grad(set_to_none=True)
  import io
  from stable_baselines3.common.vec_env import DummyVecEnv
  tmp=io.BytesIO()
  mini=RecurrentPPO('CnnLstmPolicy',DummyVecEnv([lambda:env]),n_steps=4,batch_size=4,seed=17,device='cuda',
      policy_kwargs=dict(features_extractor_class=train.SpatialMultiScaleFollowingCNN,features_extractor_kwargs=dict(features_dim=256),
                         lstm_hidden_size=256,net_arch=dict(pi=[64],vf=[64]),log_std_init=-1.15))
  mini.save(tmp)
  tmp.seek(0)
  restored=RecurrentPPO.load(tmp,device='cuda')
  assert type(restored.policy.features_extractor) is train.SpatialMultiScaleFollowingCNN
  assert all(torch.equal(v,restored.policy.state_dict()[k]) for k,v in mini.policy.state_dict().items())
  a0=mini.predict(obs,deterministic=True)[0]
  a1=restored.predict(obs,deterministic=True)[0]
  assert np.allclose(a0,a1,rtol=0,atol=1e-6) and np.isfinite(a1).all()
  print('G_SAVE_LOAD_OK',a1,flush=True)
  del restored,mini,tmp""")
s=sub(s,'data=dict(steps=12','data=dict(visual_encoder="SpatialMultiScaleFollowingCNN",spatial_attention=train.SPATIAL_G_CONFIG,branch_dims=[512,2048],save_reload=True,steps=12')
Path('smoke.py').write_text(s)
for path in (netpath,Path('smoke.py'),Path('train40.py')):
    compile(path.read_text(),str(path),'exec')
assert Path('logs/preflight.exit').read_text().strip()=='0'
Path('logs/preflight.ok').touch()
print('SMOKE_READY')
info=read(M/'RUN_ID.json')
meta=read(D/'provenance/plan.json')
screen=read(E/'plan.json')
enc=dict(visual_encoder='SpatialMultiScaleFollowingCNN',branch_dims=[512,2048],fusion_in=2560,
 spatial_attention=dict(branches=['shallow','deep'],position='after_relu_before_pool',reduce=['mean','max'],kernel=7,padding=3,bias=False,gate='sigmoid',shared=False))
meta.update(experiment=meta['experiment'].replace('D256','G256 multiscale spatial attention'),root=str(G),run_id=G.name,
    config_source=info['run_id'],base_config_sha256=sha(M/'config.json'),parameters=1753549,auto_eval=True,
    screen_rounds=list(range(16,513,16)),screen_ids=[100,127],eval_ids=[0,99],validation_split='val',order=screen['order'],
    base_commit='833a8b89adb1452d44516a89398db300bbccaba4',reference_run=read(G/'provenance/source.json')['encoder_reference'],**enc)
assert meta['parent_checkpoint'] is None and meta['start_round']==0 and meta['end_round']==512
write(G/'provenance/plan.json',meta)
cfg=read(M/'config.json')
assert sha(M/'config.json')==info['config_sha256'] and cfg==read(D/'provenance/expected-config.json')
cfg=json.loads(json.dumps(cfg).replace(info['root'],str(G)))
cfg.update(**enc)
assert cfg['routes']==read(G/'results/banks.json')==read(M/'banks.json')
assert cfg['output']==str(G/'results/training') and cfg['source_world_template']==str(G/'gazebo/gazebo-occlusion-one-pillar/one_pillar.sdf')
assert cfg['resume'] is None and cfg['learning_rate']==0.0001 and cfg['seed']==17 and cfg['batch_size']==64
assert cfg['stage']=='B' and not cfg['transverse_clearance_shaping'] and not cfg['clearance_penalty']
assert cfg['environments']==8 and cfg['n_steps']==256 and cfg['steps']==1048576 and cfg['horizon']==800
assert cfg['reward']['center_weight']==cfg['reward']['vertical_center_weight']==.3
write(G/'provenance/expected-config.json',cfg)
print('CONFIG_READY',meta['run_id'],meta['parameters'],meta['expected_steps'])

import shutil
for n in ('select100.py','validate100.py'):
    shutil.copyfile(D/n,G/n)
assert sha(E/'score40.py')==sha(G/'score40.py')
s=(E/'screen.py').read_text()
s=sub(s,'range(1040,1537,16)','range(16,513,16)')
s=sub(s,'checkpoint(1536)','checkpoint(512)')
s=sub(s,'[1024] if probe','[ROUNDS[0]] if probe')
s=sub(s,'   if env is None:',"""   assert model.policy.features_extractor.fusion[0].in_features==2560
   assert model.policy.features_extractor.__class__.__name__=='SpatialMultiScaleFollowingCNN'
   assert sum(t.numel() for t in model.policy.parameters())==1753549
   if env is None:""")
(G/'screen.py').write_text(s)
s=(E/'pipeline.sh').read_text()
s=sub(s,'TRAINING 1024 -> 1536','TRAINING G256 0 -> 512')
s=sub(s,'logs/probe.exit','logs/smoke.exit')
(G/'pipeline.sh').write_text(s)
for rel,h in orig_manifest.items():
    if rel==netpath or rel.name in ['smoke.py','train40.py'] or rel.parts[0]=='provenance':continue
    if str(rel)=='env.sh':
        assert (G/rel).read_text().splitlines()[1:]==(D/rel).read_text().splitlines()[1:]
        assert (G/rel).read_text().splitlines()[0].endswith('runtime/setup.sh"')
    elif str(rel)=='gazebo/cityb.py':assert (G/rel).read_text()==isolated_city_module()
    else:assert sha(G/rel)==h,rel
diff=[]
for base,files in [(D,[netpath,Path('smoke.py'),Path('train40.py')]),(E,[Path('screen.py'),Path('pipeline.sh')])]:
    for f in files:
        orig=(base/f).read_text().splitlines(True)
        new=(G/f).read_text().splitlines(True)
        diff.extend(difflib.unified_diff(orig,new,'a/'+str(f),'b/'+str(f)))
Path('provenance/architecture.diff').write_text(''.join(diff))
for p in G.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
print('SCORING_AND_DIFF_OK',len(diff))

