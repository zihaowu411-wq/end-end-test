"""Aggregate-only GC-VAT assessment. The original trainer and all checkpoints are read-only."""
from pathlib import Path
import os, sys, hashlib, json, math, fcntl, time, argparse, shutil
from collections import Counter
R = Path(__file__).resolve().parent.parent
P = R / "src-bcc8/projects/gc-vat-3d-to-3d"
sys.path.insert(0, str(P))
from gcvat.archive import SOURCE_SHA, CORE_SHA, REFERENCE, REFERENCE_SHA, verify, unpack
from gcvat.metrics import score, rank
from gcvat.protocol import RUN_KEY, FORMAL, VALIDATION, PPO, WORKERS, ROLLOUT, C2_BUDGET, SIMPLE_CAP, SAVE_ROUNDS
ROUNDS = [100,200,300,400,500,512]
KEYS = ('episodes','successes','success_rate','valid_rate','visible_rate','safe_full_routes',
        'all_checkpoints','collisions','altitude_boundaries','horizontal_boundaries')

def check(ok, msg):
    if not ok:raise ValueError(msg)

def read(p):
    return json.loads(p.read_bytes())

def write(p,data):
    with p.open('x', encoding='utf8') as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())

def baseline():
    verify(REFERENCE,REFERENCE_SHA)
    ref=read(REFERENCE)
    check((ref["first_seed"],ref["last_seed"],ref["episodes"])==(28400,28499,100),"reference seeds")
    check(ref['model_sha256']=='315180ffd6ddda09c1f188b36b1a8b24b5bb8ddb039a9dbcca83ca945896e6fb',"reference actor")
    check(ref['end_reasons']==dict(completed=99,collision=1),"reference end reasons")
    return {k:(0 if k=="horizontal_boundaries" else ref[k]) for k in KEYS}

def initial():
    return dict(episodes=0,successes=0,valid_sum=0.,visible_sum=0.,safe_full_routes=0,
                all_checkpoints=0,collisions=0,altitude_boundaries=0,horizontal_boundaries=0,
                weave=0,**{"figure-eight":0})

def accumulate(a,r):
    a['episodes'] += 1
    a['successes'] += int(r['success_at_95_percent'])
    a['valid_sum'] += r['valid']
    a['visible_sum'] += r['visible']
    a['safe_full_routes'] += int(r['safe_full_route'])
    a['all_checkpoints'] += int(r['route_checkpoints_reached']==4)
    a['collisions'] += int(r['collision'])
    a['altitude_boundaries'] += int(r['altitude_breach'])
    a['horizontal_boundaries'] += int(r['horizontal_breach'])
    a[r['route_mode']] += 1

def result(a):
    n=a['episodes']
    data={k:a[k] for k in KEYS if k in a}
    data.update(valid_rate=a['valid_sum']/n,visible_rate=a['visible_sum']/n,success_rate=a['successes']/n)
    check(n==a["weave"]+a["figure-eight"] and all(0<=data[k]<=1 for k in ('success_rate','visible_rate','valid_rate')), "aggregate bounds")
    return {k:data[k] for k in KEYS}

def panel(env,actor_file,sha,seeds,folder):
    import torch
    from gcvat.policy import load_actor
    verify(actor_file,sha)
    folder.mkdir(exist_ok=True)
    log=folder/"counts.jsonl"
    a=initial()
    if log.exists():
        for i,line in enumerate(log.read_text().splitlines(),1):
            entry=json.loads(line)
            check(entry["actor"]==sha and entry["summary"]["episodes"]==i and entry["first"]==seeds[0],"progress mismatch")
            a=entry["summary"]
    check(a["episodes"]<=len(seeds),"excess episodes")
    if a["episodes"]==len(seeds):return result(a)
    policy=load_actor(actor_file)
    for seed in seeds[a["episodes"]:]:
        frame,info=env.reset(seed=seed)
        hidden=torch.zeros(1,256)
        frames=[]
        for _ in range(env.duration):
            action,hidden=policy.choose(frame,hidden)
            frame,reward,failed,timeout,info=env.step(action)
            frames.append({k:(v.item() if hasattr(v,"item") else v) for k,v in info.items()})
            if failed or timeout:break
        else:raise RuntimeError("Missing horizon")
        accumulate(a,score(seed,frames))
        with log.open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(first=seeds[0],actor=sha,summary=a),allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
        if a["episodes"]==len(seeds) or a["episodes"]%10==0:
            print(folder.name,a["episodes"],"/",len(seeds),flush=True)
    return result(a)

def candidates(training):
    st=read(training/'status.json')
    check(st['status']=='trained' and st['simple_steps']==SIMPLE_CAP and st['c2_steps']==C2_BUDGET and len(st['candidates'])==6, "training incomplete")
    from gcvat.protocol import LIMITS
    check(st["stages"]=={k:v*2048 for k,v in LIMITS.items()} and st["fixed_schedule"]==RUN_KEY,"wrong stages")
    cand=[]
    for p,idx in zip(st["candidates"],ROUNDS):
        d=Path(p).resolve()
        check(R in d.parents and d.parent.name=="checkpoints" and d.relative_to(R).parts[0].startswith("bcc8"),"candidate location")
        m=read(d/"meta.json")
        check((m["phase"],m["smoke"],m["round"],m["steps"],m["ppo"],m["source"],m["core"],m["fixed_schedule"])==
              ("C2",False,idx,idx*2048,PPO,SOURCE_SHA,CORE_SHA,"bcc8-fde097a93ee0"),"candidate mismatch")
        verify(d/"actor.pt",m["actor_sha256"])
        verify(d/"training.pt",m["training_sha256"])
        cand.append(dict(actor=str(d/"actor.pt"),sha256=m["actor_sha256"],steps=m["steps"]))
    return cand

def check_settings():
    check((WORKERS,ROLLOUT,C2_BUDGET,SIMPLE_CAP,SAVE_ROUNDS)==(8,256,1048576,2637824,100),"wrong protocol")
    check(tuple(FORMAL)==tuple(range(28400,28500)) and tuple(VALIDATION)==tuple(range(81000,81008)), "wrong panels")
    verify(P/"gcvat/official.py",CORE_SHA)
    verify(REFERENCE,REFERENCE_SHA)
    check(baseline()["episodes"]==100,"reference mismatch")

def safety_copy(cand,folder):
    # Keep immutable server-side checkpoint copies in addition to the run folders.
    folder.mkdir(exist_ok=True)
    for c in cand:
        src=Path(c['actor']).parent
        m=read(src/'meta.json')
        dest=folder/src.name
        dest.mkdir(exist_ok=True)
        for name,h in [('actor.pt',c['sha256']),('training.pt',m['training_sha256']),('meta.json',hashlib.sha256((src/'meta.json').read_bytes()).hexdigest())]:
            if not (dest/name).exists():
                with (src/name).open('rb') as srcfile,(dest/name).open('xb') as out:
                    shutil.copyfileobj(srcfile,out)
            verify(dest/name,h)

def assess(folder):
    import torch
    from gcvat.environment import make_env
    torch.set_num_threads(1)
    training=folder/"training"
    sel=folder/"selection"
    check(read(sel/"mode.json")["mode"]=="aggregate_only","not assigned for aggregate-only evaluation")
    final=folder/"aggregate"
    final.mkdir(exist_ok=True)
    check(not (final/"metrics.json").exists(),"already evaluated")
    cand=candidates(training)
    safety_copy(cand,folder/'model-vault')
    work=final/("session-"+str(time.time_ns()))
    work.mkdir()
    env=make_env(unpack(work),work/"sim","C2",record=False)
    try:
        for c in cand:
            c["summary"]=panel(env,Path(c["actor"]),c["sha256"],VALIDATION,sel/f"val-{c['steps']}")
        winner=max(cand,key=rank)
        lock=sel/"locked-actor.pt"
        if not lock.exists():
            with Path(winner["actor"]).open("rb") as src,lock.open("xb") as dst:
                shutil.copyfileobj(src,dst)
        verify(lock,winner["sha256"])
        locked=dict(candidates=cand,selected=winner,validation=list(VALIDATION),source=SOURCE_SHA,core=CORE_SHA)
        if not (sel/"selection.json").exists():write(sel/"selection.json",locked)
        check(locked==read(sel/"selection.json"),"locked selection mismatch")
        scored=panel(env,lock,winner["sha256"],FORMAL,final/"evaluation")
        verify(lock,winner["sha256"])
        log=(final/"evaluation/counts.jsonl").read_text().splitlines()
        end=json.loads(log[-1])["summary"]
        check((len(log),end["episodes"],end["weave"],end["figure-eight"])==(100,100,46,54),"panel incomplete")
        check(scored==result(end),"summary mismatch")
        # Compare aggregate statistics only. No pairing of outcomes.
        report={"GC-VAT":scored,"PPO173":baseline()}
    finally:
        env.close()
    safety_copy(cand,folder/'model-vault')
    write(final/'metrics.json',report)
    print("Verified totals",json.dumps(report),flush=True)

