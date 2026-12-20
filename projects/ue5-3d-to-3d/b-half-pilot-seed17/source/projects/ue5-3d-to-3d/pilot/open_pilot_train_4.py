
"""Gated Stage B half-budget runner; does not opt into any later stage."""
from contextlib import ExitStack
from pathlib import Path
import hashlib,json,os,random,sys,time
import torch
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from combine_worlds import EightLaneVec
from recurrent_visual import StageBPPOPlan
from open_pilot_factory_1 import create_group
from open_pilot_eval_2 import Evaluator,load_ledger
ROUNDS,STEPS,SEED=256,2048,17

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def atomic(path,v):
    assert not path.exists()
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('x') as f:
        json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.rename(path)

def event(path,v):
    with path.open('a') as f:
        f.write(json.dumps(v,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

class Episodes(BaseCallback):
    def __init__(self,root):
        super().__init__();self.root=root
    def _on_step(self):
        for i,(x,done) in enumerate(zip(self.locals['infos'],self.locals['dones'])):
            if done:
                v={k:y for k,y in x.items() if k!='terminal_observation'}
                event(self.root/'training-episodes.jsonl',dict(lane=i,interactions=self.num_timesteps,**v))
        return True

class AfterUpdatePPO(RecurrentPPO):
    after_update=None
    def train(self):
        super().train()
        if self.after_update is not None:self.after_update(self)

def evaluate(ev,kind,model,j,out):
    expected=dict(model_screen=16,model_review=32,independent_acceptance=20)[kind]
    assert len(ev.groups[kind])==expected
    rows=[]
    f=out/f'{kind}-{j:04d}.jsonl';assert not f.exists()
    for e in ev.groups[kind]:
        try:row=ev.run_episode(e,model)
        except Exception as exc:
            event(f,dict(technical_error=repr(exc),id=e['id']))
            raise
        event(f,row);rows.append(row)
    def n(reason):return sum(reason in z['reasons'] for z in rows)
    def mean(key):return float(np.mean([z[key] for z in rows]))
    d=dict(round=j,episodes=len(rows),success=sum(z['success'] for z in rows),
           collision=n('collision'),horizontal_out=n('horizontal_out'),too_high=n('too_high'),too_low=n('too_low'),
           etr=mean('etr'),p05=float(np.quantile([z['clearance_min_m'] for z in rows],.05)),
           horizontal=mean('horizontal_center_error'),vertical=mean('vertical_center_error'),visibility=mean('visible_steps')/240.,distance_mae_m=mean('distance_mae_m'),mean_inference_ms=mean('mean_inference_ms'),episodes_sha256=digest(f))
    atomic(f.with_suffix('.json'),d)
    return d

def rank(r):
    return (-r['success'],sum(r[k] for k in ('collision','horizontal_out','too_high','too_low')),
        -r['etr'],-r['p05'],r['horizontal'],r['vertical'],r['round'])

def save_checkpoint(model,destination):
    # The runtime-only post-update closure owns live transport and thread locks.
    model.save(destination,exclude=['after_update'])

def verify_permit(d):
    p=Path('reports/cityenviron-b-open-pilot-candidate-ledger-1/manifest.json')
    assert d['ledger_sha256']==digest(p)
    assert d['allow_b_half_budget'] is True and d['interactions']==ROUNDS*STEPS and d['seed']==SEED
    assert all(d[k] is True for k in ('native_train_replay','native_eval_replay','representative_rgb_reviewed','archive_restore_reviewed'))
    paths=d['verified_files'];assert len(paths)>=8
    for f,sha in paths.items():assert digest(Path(f))==sha

def run(out,permit):
    verify_permit(permit)
    ledger=load_ledger();assert ledger['half_budget']['B']==ROUNDS
    checkpoints=out/'checkpoints';checkpoints.mkdir()
    screened=[]
    with ExitStack() as stack:
        groups=[create_group(i,out,stack) for i in (0,1)]
        env=EightLaneVec(*(g[0] for g in groups));stack.callback(env.close)
        ev=Evaluator(out/'eval-runtime',(8993,8994),ledger);stack.callback(ev.close)
        kwargs=StageBPPOPlan(8).algorithm_kwargs();assert kwargs['seed']==SEED
        model=AfterUpdatePPO('CnnLstmPolicy',env,verbose=1,**kwargs)
        assert model.device.type=='cuda' and model.n_steps*env.num_envs==STEPS and not model.policy.optimizer.state
        atomic(out/'RUN_STARTED.json',dict(seed=SEED,budget=ROUNDS*STEPS,ledger_sha256=permit['ledger_sha256'],time=time.time()))
        then=time.monotonic()
        def complete_round(m):
            assert m.num_timesteps%STEPS==0
            j=m.num_timesteps//STEPS; assert 1<=j<=ROUNDS and len(m.policy.optimizer.state)>0
            metrics={k:float(v) for k,v in m.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v) and np.isfinite(v)}
            event(out/'updates.jsonl',dict(round=j,interactions=m.num_timesteps,elapsed_s=time.monotonic()-then,adam_entries=len(m.policy.optimizer.state),metrics=metrics))
            if j%8==0:
                f=checkpoints/f'round-{j:04d}.zip';tmp=f.with_suffix('.partial.zip')
                save_checkpoint(m,tmp);os.replace(tmp,f)
                rng=checkpoints/f'round-{j:04d}.rng.pt'
                rg=checkpoints/f'round-{j:04d}.rng.partial.pt'
                torch.save(dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),
                    worlds=[dict(rng=[x.bit_generator.state for x in g[1].rng],rig_route_ids=g[1].rig_ids,active=g[1].active,spare=g[1].spare) for g in groups]),rg)
                os.replace(rg,rng)
                atomic(f.with_suffix('.json'),dict(round=j,bytes=f.stat().st_size,sha256=digest(f),model_and_adam=True,rng_file=str(rng),rng_sha256=digest(rng),exact_continuation_from_world_snapshot=False))
            if j%32==0:screened.append(evaluate(ev,'model_screen',m,j,out))
        model.after_update=complete_round
        model.learn(total_timesteps=ROUNDS*STEPS,callback=Episodes(out))
        assert model.num_timesteps==ROUNDS*STEPS and len(screened)==8
        reviewed=[]
        for j in sorted({ROUNDS,*[r['round'] for r in sorted(screened,key=rank)[:3]]}):
            f=checkpoints/f'round-{j:04d}.zip'
            assert digest(f)==json.loads(f.with_suffix('.json').read_text())['sha256']
            candidate=RecurrentPPO.load(f,device='cuda');assert candidate.policy.optimizer.state
            reviewed.append(evaluate(ev,'model_review',candidate,j,out))
            del candidate
        winner=sorted(reviewed,key=rank)[0]['round'];f=checkpoints/f'round-{winner:04d}.zip'
        atomic(out/'LOCKED_CANDIDATE.json',dict(round=winner,interactions=winner*STEPS,model=str(f),bytes=f.stat().st_size,sha256=digest(f),screen=screened,review=reviewed))
        exact=RecurrentPPO.load(f,device='cuda')
        acceptance=evaluate(ev,'independent_acceptance',exact,winner,out)
        atomic(out/'STAGE_B_RESULT.json',dict(accepted=acceptance['success']>=19,budget=ROUNDS*STEPS,selected_round=winner,checkpoint_sha256=digest(f),independent=acceptance,next_stage_started=False))
if __name__=='__main__':
    run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))
