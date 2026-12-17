"""Run one isolated GC-VAT B/C1/C2 experiment and calculate aggregate metrics on the server."""
import argparse,json,sys,subprocess,os,time,re,fcntl
from pathlib import Path
from assessment import R, P, read, write, check, check_settings, verify, assess
from gcvat.protocol import STAGES,LIMITS,TRAIN_SEED,RUN_KEY

def call(*args):
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"),*args,flush=True)
    subprocess.run([sys.executable,"-B","-u",*map(str,args)],check=True,cwd=P)

def validate_smoke(t):
    st=read(t/'status.json')
    check(st['status']=='smoke_passed' and st['stages']==dict.fromkeys(STAGES,2048) and not st['candidates'] and st['total_steps']==6144,'smoke status')
    check(st['fixed_schedule']==RUN_KEY and read(t/'run.json')['seed']==90901,'smoke config')
    for k in STAGES:
        init=read(t/k/'initialization.json')
        check(init['mode']==('scratch' if k=='B' else 'previous_actor_critic') and init['adam_state_entries']==0 and init['gru_zeros'] and init['batch']==2048 and init['workers']==8 and init['rollout']==256 and init['actions']==9,'initial state')
        row=read(t/k/'updates.jsonl')
        check(row['steps']==2048 and row['round']==1 and row['phase']==k,'rollout mismatch')
        worlds=list((t/k).glob('sim-*/world-check.json'))
        check(len(worlds)==8 and all(read(f)['stage']==k for f in worlds),'missing simulated world')
        ck=t/'checkpoints'/f'{k}-000001-0000002048'
        verify(ck/'training.pt',read(ck/'meta.json')['training_sha256'])
    for pair in ['B-C1','C1-C2']:
        record=read(t/f'transition-{pair}.json')
        check(record['optimizer']=='new Adam' and record['samples']==2048 and record['dropped_partial']==0,'transition')

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["check","train","resume","assess"])
    cli.add_argument("out",type=Path)
    cli.add_argument("--previous",type=Path)
    a=cli.parse_args()
    folder=a.out.resolve()
    check(Path.cwd()==P and folder.parent==R and re.fullmatch(r'bcc8(?:-[a-z0-9_-]+)?',folder.name),'bad directory')
    with (R/'gcvat.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_settings()
        c=R/'bcc-control'
        subprocess.run(['sha256sum','--quiet','-c',str(c/'code.sha256')],cwd=R,check=True)
        if a.action=="assess":
            check(a.previous is not None,'need trained run')
            folder=a.previous.resolve()
            check(folder.parent==R and folder.name.startswith('bcc8') and not (folder/'aggregate/metrics.json').exists(),'assessment output')
        else:
            folder.mkdir(exist_ok=False)
            write(folder/'start.json',dict(argv=sys.argv,pid=os.getpid(),epoch=time.time(),run=RUN_KEY))
            write(folder/'protocol.json',read(c/'plan.json'))
            t=folder/'training'
            if a.action=="check":
                call("-m","unittest","discover","-s","tests","-v")
                call("train.py","--smoke","--smoke-workers",8,"--output",t)
                validate_smoke(t)
                write(folder/'complete.json',dict(phase="smoke_passed",run=RUN_KEY,epoch=time.time()))
                return
            if a.action=="train":
                check(folder==R/'bcc8' and a.previous is not None,'unique start requires passed check')
                smoke=a.previous.resolve()
                check(smoke.parent==R and smoke.name.startswith("bcc8-check") and read(smoke/'complete.json')['run']==RUN_KEY,'wrong smoke')
                validate_smoke(smoke/'training')
                call("train.py","--fixed","--output",t)
            else:
                check(a.previous is not None,'missing checkpoint')
                prev=a.previous.resolve()
                check(prev.parent.parent==R and prev.parent.name.startswith('bcc8') and prev.name=='training' and read(prev/'latest.json')['fixed_schedule']==RUN_KEY,'invalid resume')
                call("train.py","--resume",prev,"--output",t)
        st=read(folder/'training/status.json')
        check(st['status']=='trained' and st['total_steps']==3686400 and st['fixed_schedule']==RUN_KEY,'incomplete training')
        sel=folder/'selection'
        if not sel.exists():
            sel.mkdir()
            write(sel/'mode.json',dict(mode="aggregate_only",run=RUN_KEY))
        print("All training completed, starting aggregate-only assessment",flush=True)
        assess(folder)
        check(read(folder/'aggregate/metrics.json')['GC-VAT']['episodes']==100,'incomplete panel')
        write(folder/'complete.json',dict(run=RUN_KEY,epoch=time.time(),episodes=100))

if __name__=='__main__':main()
