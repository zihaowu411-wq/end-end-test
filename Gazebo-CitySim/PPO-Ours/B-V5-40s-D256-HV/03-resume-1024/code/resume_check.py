from train40 import *
import v5ppo
v5ppo.preflight()
assert read(S/'banks.json')==read(R/'parent/banks.json')
assert checked(START)==PARENT_HASH
assert hasattr(SubprocVecEnv,'_reset_seeds')
assert Path(train.__file__).resolve().is_relative_to(R)
assert digest(R/'parent/config.json')==read(R/'parent/RUN_ID.json')['config_sha256']
torch.set_num_threads(1)
m=PPO40.load(source(START),device='cuda',force_reset=True)
assert (m.seed,m.num_timesteps,m._n_updates,m.n_envs,m.n_steps,m.batch_size)==(17,2097152,4417,8,256,64)
assert m.learning_rate==LR and m.clip_range(1.)==.2
assert m.observation_space.shape==(3,224,224)
assert (m.policy.features_extractor.network[6].output_size,m.policy.lstm_actor.hidden_size)==((8,8),256)
with zipfile.ZipFile(source(START)) as z:
 o=torch.load(io.BytesIO(z.read('policy.optimizer.pth')),weights_only=True,map_location='cpu')
now=m.policy.optimizer.state_dict()
assert now['param_groups']==o['param_groups'] and now['state'].keys()==o['state'].keys()
assert all(torch.equal(t,now['state'][k][j].detach().cpu()) for k,v in o['state'].items() for j,t in v.items())
assert {int(x["step"]) for x in now["state"].values()}=={135324}
assert torch.cuda.is_available()

import tracking_env
conf=read(R/'parent/config.json')
assert conf['reward']==tracking_env.safe_tracking_reward_config(2.,vertical_center=True)
assert conf['stage']=='B' and not conf['transverse_clearance_shaping'] and not conf['clearance_penalty']
assert (m.policy.features_extractor.network[8].in_features,m.policy.features_extractor.network[8].out_features)==(2048,256)
assert sum(t.numel() for t in m.policy.parameters())==1622081
assert all(x['valid'] for x in SAMPLERS) and sum(x['checked'] for x in SAMPLERS)==1452
assert read(R/'provenance/plan.json')['parent_sha256']==PARENT_HASH
print('CHECKPOINT_OK',m.num_timesteps,m._n_updates,m.learning_rate,END*UNIT,PARENT_HASH,flush=True)
(R/'logs/preflight.ok').touch()
