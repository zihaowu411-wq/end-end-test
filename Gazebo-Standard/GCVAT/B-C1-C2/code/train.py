"""Bounded GC-VAT training. Runs only when invoked on the Gazebo server."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

from gcvat.archive import (CORE_SHA, DAT_COMMIT, FREEZE_COMMIT, SOURCE_SHA, PROJECT,
                           digest, save_json, unpack, verify)
from gcvat.protocol import (ACTIONS, C2_BUDGET, PPO, ROLLOUT,
                            SAVE_ROUNDS, SIMPLE_CAP, TRAIN_SEED, WORKERS, STAGES, LIMITS, RUN_KEY)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="one full rollout in each stage")
    mode.add_argument("--fixed", action="store_true", help="Fixed pre-C2 and C2 budgets, 8 workers x 256 samples")
    mode.add_argument("--resume", type=Path, help="previous run directory, not a DAT model")
    p.add_argument("--smoke-workers", choices=[1, WORKERS], type=int, default=1)
    return p


def checkpoint(out, agent, state, candidate=False):
    import torch
    phase, iteration = state["phase"], state["round"]
    name = f"{phase}-{iteration:06d}-{state['steps']:010d}"
    folder = out / "checkpoints" / name
    folder.mkdir(parents=True, exist_ok=False)
    model = folder / "training.pt"
    data = dict(model=agent.model.state_dict(), adam=agent.optimizer.state_dict(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    torch.save(data, model)
    meta = dict(state, folder=name, source=SOURCE_SHA, core=CORE_SHA,
                training_sha256=digest(model), ppo=PPO)
    if candidate:
        actor = {k: v.detach().cpu() for k, v in data["model"].items() if k.startswith("actor")}
        torch.save(actor, folder / "actor.pt")
        meta["actor_sha256"] = digest(folder / "actor.pt")
    save_json(folder / "meta.json", meta)
    save_json(out / "latest.json", meta)
    return meta


def read_resume(path):
    meta = json.loads((path / "latest.json").read_text())
    if (meta["source"], meta["core"], meta["ppo"], meta["smoke"], meta["workers"]) != (
            SOURCE_SHA, CORE_SHA, PPO, False, WORKERS):
        raise ValueError("Checkpoint incompatible with the full Gazebo protocol")
    model = path / "checkpoints" / meta["folder"] / "training.pt"
    verify(model, meta["training_sha256"])
    return meta, model


def run(args, out, engine):
    import cv2
    import numpy as np
    import torch
    from gcvat.official import RVAT
    from gcvat.parallel import Workers
    if not torch.cuda.is_available():
        raise RuntimeError("The official trainer requires a working CUDA runtime")
    torch.set_num_threads(1)
    n = args.smoke_workers if args.smoke else WORKERS
    seed = 90901 if args.smoke else TRAIN_SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch = n * ROLLOUT
    limits={k:1 for k in STAGES} if args.smoke else LIMITS.copy()
    offsets={k:sum(limits[s]*batch for s in STAGES[:STAGES.index(k)]) for k in STAGES}
    state=dict(phase="B",round=0,steps=0,simple_steps=0,smoke=args.smoke,workers=n,seed=seed,
               restarts=0,candidates=[],gate=None,fixed_schedule=RUN_KEY,limits=limits,reward_sum=0.)
    if not args.smoke and (offsets["C2"]!=SIMPLE_CAP or batch!=2048 or seed!=17 or limits["C2"]*batch!=C2_BUDGET):
        raise RuntimeError("Wrong stage budgets")
    restored=None
    if args.resume:
        meta,model=read_resume(args.resume.resolve())
        if (meta.get("fixed_schedule")!=RUN_KEY or meta["seed"]!=seed or meta["limits"]!=limits
                or meta["steps"]!=meta["round"]*batch or meta["gate"] is not None
                or meta["simple_steps"]!=offsets[meta["phase"]]):
            raise ValueError("Not a matching B/C1/C2 checkpoint")
        state={k:meta[k] for k in (*state,"np_keys","np_pos")}
        state["restarts"]+=1
        restored=torch.load(model,weights_only=True,map_location="cpu")
    params = dict(seed=seed, smoke=args.smoke, ppo=PPO, workers=n, limits=limits,
                  steps_per_round=batch, actions=ACTIONS, source=SOURCE_SHA, upstream=DAT_COMMIT,
                  freeze=FREEZE_COMMIT, core=CORE_SHA, gate=state["gate"], resume=str(args.resume),
                  torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  wrapper_hashes={str(f.relative_to(PROJECT)): digest(f)
                                  for directory in (PROJECT, PROJECT / "gcvat")
                                  for f in sorted(directory.glob("*.py"))})
    params.update(curriculum=RUN_KEY, stage_offsets=offsets, pre_c2_steps=SIMPLE_CAP,
                  nominal_c2=C2_BUDGET, total_formal_budget=SIMPLE_CAP+C2_BUDGET,
                  fresh_start=not bool(args.resume), actor_candidates=[100,200,300,400,500,512])
    save_json(out / "run.json", params)
    inherited = None
    def transfer(stage,meta,weights):
        if state["steps"]!=limits[stage]*batch or state["round"]!=limits[stage]:
            raise RuntimeError("Incomplete stage")
        next_stage=STAGES[STAGES.index(stage)+1]
        save_json(out/("transition-"+stage+"-"+next_stage+".json"),dict(
            trigger="diagnostic_only" if args.smoke else "fixed_budget", stage=stage,next_stage=next_stage,
            samples=state["steps"], cumulative=offsets[next_stage],checkpoint=meta["folder"],
            sha256=meta["training_sha256"],optimizer="new Adam",dropped_partial=0,
            mean_reward=state["reward_sum"]/state["steps"]))
        state.update(phase=next_stage,simple_steps=offsets[next_stage],steps=0,round=0,reward_sum=0.)
        return weights
    if args.resume and state["phase"]!="C2" and state["round"]==limits[state["phase"]]:
        inherited=transfer(state["phase"],meta,restored["model"])
        restored=None
    phases=STAGES[STAGES.index(state["phase"]):]
    for stage in phases:
        if state["round"] >= limits[stage]:
            raise RuntimeError("No rounds left. Do not extend an unapproved budget.")
        gate = None  # Fixed transition only. No reward threshold can end the stage.
        stream = np.random.SeedSequence([seed, {"B":0,"C1":2,"C2":1}[stage], state["restarts"]])
        # Exclude formal and validation seed ranges even on a restart.
        seeds = [100000 + int(s) for s in stream.generate_state(n)]
        colors = [int(c) for c in np.random.SeedSequence(seed).generate_state(n)]
        work = out / stage
        work.mkdir()
        save_json(work / "workers.json", dict(seeds=seeds, color_seeds=colors))
        with Workers(engine, work, stage, seeds, colors, gate) as envs:
            agent = RVAT(envs=envs, num_envs=n, savepath=str(work / "latest-weights.pth"),
                         load=False, **PPO)
            init = "resume" if restored is not None else ("previous_actor_critic" if inherited is not None else "scratch")
            if agent.num_envs != n or agent.num_steps != 256 or agent.action_dim != 9 or agent.K_epochs != 5:
                raise ValueError("Agent parameter mismatch")
            if restored is not None:
                agent.model.load_state_dict(restored["model"], strict=True)
                agent.optimizer.load_state_dict(restored["adam"])
                torch.set_rng_state(restored["torch_rng"])
                torch.cuda.set_rng_state(restored["cuda_rng"])
                np.random.set_state(("MT19937", np.array(state["np_keys"], dtype=np.uint32),
                                     state["np_pos"], 0, 0.))
                restored = None
            elif inherited is not None:
                # Match the two independent official invocations: only weights carry over.
                agent.model.load_state_dict(inherited, strict=True)
                if not all(torch.equal(v.cpu(), inherited[k].cpu()) for k,v in agent.model.state_dict().items()):
                    raise RuntimeError("Weight transfer mismatch")
                inherited = None
            agent.global_step = state["steps"]
            agent.model.train()
            h = torch.zeros(2, n, 256, device=agent.device)
            obs = torch.as_tensor(envs.frames, device=agent.device)
            mask = torch.zeros(n, device=agent.device)
            if (init != "resume" and (agent.optimizer.state or agent.global_step or
                    init != ("scratch" if stage=="B" else "previous_actor_critic"))):
                raise RuntimeError("Incorrect phase initialization")
            if torch.count_nonzero(h).item() or torch.count_nonzero(mask).item():
                raise RuntimeError("Unexpected GRU memory")
            receipt = dict(phase=stage, mode=init, workers=n, rollout=agent.num_steps,
                           batch=batch, initial_step=agent.global_step, gru_zeros=True,
                           adam_state_entries=len(agent.optimizer.state), actions=agent.action_dim,
                           epochs=agent.K_epochs, initial_round=state["round"])
            save_json(work / "initialization.json",receipt)
            print("INITIALIZATION VERIFIED",json.dumps(receipt),flush=True)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            update_count = 0

            def inspect_step(opt, _args, _kwargs):
                nonlocal update_count
                update_count += 1
                if not all(torch.isfinite(x.grad).all().item() for x in agent.model.parameters()
                           if x.grad is not None):
                    raise FloatingPointError("Nonfinite gradient")

            if args.smoke:
                agent.optimizer.register_step_pre_hook(inspect_step)
                before = {k: v.detach().clone() for k, v in agent.model.named_parameters()}
            while state["round"] < limits[stage]:
                previous = envs.stats.copy()
                start_steps = envs.steps
                h, obs, mask = agent.sample_update(h, obs, mask)
                state["round"] += 1
                used = envs.steps - start_steps
                state["steps"] += used
                if agent.global_step != state["steps"] or used != batch or envs.switch:
                    raise RuntimeError("Environment step count mismatch")
                if not torch.stack([torch.isfinite(x).all() for x in agent.model.parameters()]).all():
                    raise FloatingPointError("Nonfinite parameter")
                r, episodes, valid, visible, collisions = (envs.stats - previous).tolist()
                state["reward_sum"] += r
                row = dict(phase=stage, steps=state["steps"], round=state["round"],
                           cumulative_steps=state["simple_steps"]+state["steps"],
                           stage_mean_diagnostic=state["reward_sum"]/state["steps"],
                           samples=used, mean_reward=r/used, episodes=int(episodes),
                           valid_per_executed_step=valid/used, visible_per_executed_step=visible/used,
                           collisions=int(collisions), gate_mean=None,
                           switch=envs.switch, elapsed_s=time.monotonic()-started,
                           peak_vram_bytes=torch.cuda.max_memory_allocated())
                row["steps_per_second"] = envs.steps / row["elapsed_s"]
                with (work / "updates.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                print(json.dumps(row, allow_nan=False), flush=True)
                end = state["round"] == limits[stage]
                candidate = (not args.smoke and stage == "C2"
                             and (state["round"] % SAVE_ROUNDS == 0 or end))
                if end or candidate or state["round"] % 25 == 0 or (stage=="C1" and state["round"]==limits["C1"]-8):
                    rng = np.random.get_state()
                    state.update(np_keys=rng[1].tolist(), np_pos=int(rng[2]))
                    if candidate:
                        name = f"{stage}-{state['round']:06d}-{state['steps']:010d}"
                        state["candidates"].append(str(out / "checkpoints" / name))
                    meta = checkpoint(out, agent, state, candidate=candidate)
                if end:
                    break
            if args.smoke:
                if update_count != PPO["K_epochs"]:
                    raise RuntimeError("Wrong number of optimizer steps")
                for prefix in ("actor", "critic"):
                    if not any(not torch.equal(before[k], v) for k, v in agent.model.named_parameters()
                               if k.startswith(prefix)):
                        raise RuntimeError(f"{prefix} did not change")
                from gcvat.policy import smoke_reload
                smoke_reload(agent, obs, work / "latest-weights.pth")
            if stage!="C2":
                inherited=transfer(stage,meta,agent.model.state_dict())
    save_json(out / "status.json", dict(status="smoke_passed" if args.smoke else "trained",
                                      candidates=state["candidates"], simple_steps=state["simple_steps"],
                                      c2_steps=state["steps"],fixed_schedule=RUN_KEY,
                                      stages={k:limits[k]*batch for k in STAGES},
                                      total_steps=state["simple_steps"]+state["steps"]))


def main():
    args = parser().parse_args()
    if not args.smoke and (args.smoke_workers != 1 or not (args.fixed or args.resume)):
        raise ValueError("Use --fixed to start or --resume only for an actual interruption")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        run(args, out, unpack(out))
    except BaseException as error:
        save_json(out / "status.json", dict(status="interrupted", reason=str(error)))
        raise


if __name__ == "__main__":
    main()
