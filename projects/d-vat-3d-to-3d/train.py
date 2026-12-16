"""Server-only launch. No implicit long training budget."""
import argparse
from functools import partial
import json
import math
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from dvat.archive import digest, unpack
from dvat.config import ENV_COUNT, SAC_PARAMS, SOURCE_SHA, STAGES
from dvat.environment import make_env
from dvat.policy import AsymmetricPolicy, build, infer, load_actor


def checkpoint(model, out, stage, replay):
    name = f"step-{model.num_timesteps:010d}"
    tmp = out / (name + ".writing")
    tmp.mkdir()
    model.save(tmp / "sac.zip")
    torch.save(model.actor.state_dict(), tmp / "actor.pt")
    if replay:
        model.save_replay_buffer(tmp / "replay.pkl")
    metadata = dict(stage=stage, num_envs=model.n_envs, steps=model.num_timesteps,
                    updates=model._n_updates, source=SOURCE_SHA,
                    model_sha256=digest(tmp / "sac.zip"), replay=replay)
    (tmp / "state.json").write_text(json.dumps(metadata, indent=2))
    tmp.rename(out / name)
    print("Saved", name, flush=True)
    return out / name


def restore(path, env, args):
    # Only load archives produced in trusted runs. Resuming restarts episodes.
    meta = json.loads((path / "state.json").read_text())
    if meta["source"] != SOURCE_SHA or digest(path / "sac.zip") != meta["model_sha256"]:
        raise ValueError("Incompatible checkpoint")
    if args.resume and (args.stage != meta["stage"] or env.num_envs != meta["num_envs"]):
        raise ValueError("Resume requires same stage and environment count")
    model = SAC.load(path / "sac.zip", env=env, device=args.device, seed=args.seed)
    if not isinstance(model.policy, AsymmetricPolicy):
        raise TypeError("Expected the D-VAT policy")
    if args.resume:
        model.load_replay_buffer(path / "replay.pkl")
    else:
        # Keep D-VAT weights and optimizer. Start a new stage with fresh replay.
        model.num_timesteps = model._episode_num = model._n_updates = 0
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--stage", choices=STAGES, required=True)
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument("--smoke", action="store_true", help="four interactions and one update")
    budget.add_argument("--steps", type=int, help="additional transitions across workers")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--resume", type=Path, help="trusted checkpoint folder including replay")
    init.add_argument("--init-from", type=Path, help="previous D-VAT stage checkpoint folder")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=ENV_COUNT)
    p.add_argument("--checkpoint-every", type=int, default=100000)
    p.add_argument("--save-replay", action="store_true", help="about 6.2 GiB extra per checkpoint")
    args = p.parse_args()
    if args.smoke:
        if args.resume or args.init_from:
            p.error("Smoke starts from random weights")
        args.envs, args.steps, args.save_replay = 1, 4, True
        args.checkpoint_every = 4
    if min(args.envs, args.steps, args.checkpoint_every) <= 0:
        p.error("All counts must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    engine = unpack(out)
    options = dict(learning_starts=3, batch_size=4, train_freq=1, buffer_size=16) if args.smoke else {}
    params = {**SAC_PARAMS, **options}
    log = dict(vars(args), source_sha256=SOURCE_SHA, sac=params, torch=torch.__version__)
    (out / "run.json").write_text(json.dumps(log, default=str, indent=2))
    workers = [partial(make_env, engine, out/f"sim-{i}", args.stage) for i in range(args.envs)]
    env = VecMonitor(SubprocVecEnv(workers, start_method="spawn"), str(out / "monitor.csv"))
    try:
        model = (restore(args.resume or args.init_from, env, args) if args.resume or args.init_from
                 else build(env, args.device, args.seed, pretrained=not args.smoke, **options))
        model.set_logger(configure(str(out), ["stdout", "csv"]))
        stride = model.train_freq.frequency * args.envs
        left = math.ceil(args.steps / stride)
        while left:
            n = min(left, math.ceil(args.checkpoint_every/stride))
            model.learn(n*stride, reset_num_timesteps=False, log_interval=5)
            left -= n
            if not all(torch.isfinite(t).all().item() for t in model.policy.parameters()):
                raise FloatingPointError("Nonfinite policy parameters")
            saved = checkpoint(model, out, args.stage, args.save_replay)
        if args.smoke:
            if model._n_updates != 1:
                raise RuntimeError("Expected one SAC update")
            actor = load_actor(saved / "actor.pt", env, args.device)
            frames = env.reset()["rgb"][0]
            model.policy.set_training_mode(False)
            if not torch.allclose(torch.tensor(infer(actor, frames)),
                                  torch.tensor(infer(model.actor, frames)), atol=1e-6):
                raise RuntimeError("Actor reload mismatch")
            print("Smoke passed. No performance estimate.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
