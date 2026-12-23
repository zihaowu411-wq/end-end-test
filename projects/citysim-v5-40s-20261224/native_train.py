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
from dvat.config import (ENV_COUNT, SAC_PARAMS, SOURCE_SHA, STAGES, PROTOCOL, LEARN_STEPS,
                         OFFICIAL_REVISION, D_MIN, D_MAX, SCALE, GAP)
from dvat.environment import make_env
from dvat.policy import AsymmetricPolicy, build, infer, load_actor


def schedule(start, stop, stride, save_every, learn_steps=LEARN_STEPS):
    """Split only on a complete rollout; preserve upstream warmup resets across checkpoints."""
    if min(stride, save_every, learn_steps) <= 0:
        raise ValueError("positive intervals required")
    if start < 0 or stop <= start or any(i % stride for i in (start, stop, save_every)):
        raise ValueError("invalid rollout alignment")
    block = math.ceil(learn_steps/stride)*stride
    while start < stop:
        progress = start % block
        end = min(stop, start + block - progress, start + save_every - start % save_every)
        yield end, end - start, not progress, (end == stop or end % save_every == 0)
        start = end


def checkpoint(model, out, stage, replay, total):
    name = f"step-{total:010d}"
    tmp = out / (name + ".writing")
    tmp.mkdir()
    model.save(tmp / "sac.zip")
    torch.save(dict(protocol=PROTOCOL, actor=model.actor.state_dict()), tmp / "actor.pt")
    if replay:
        model.save_replay_buffer(tmp / "replay.pkl")
    metadata = dict(stage=stage, protocol=PROTOCOL, num_envs=model.n_envs, steps=total,
                    local_steps=model.num_timesteps, replay_sha256=digest(tmp / "replay.pkl") if replay else None,
                    updates=model._n_updates, source=SOURCE_SHA,
                    model_sha256=digest(tmp / "sac.zip"), replay=replay)
    (tmp / "state.json").write_text(json.dumps(metadata, indent=2))
    tmp.rename(out / name)
    # Only this new run's own replay slot is rotated. Never touch a past experiment.
    # An interrupted write leaves the previous complete checkpoint restorable.
    if replay:
        (out / name / "replay.pkl").replace(out / "latest-replay.pkl")
        pointer = out / "resume.tmp"
        pointer.write_text(name)
        pointer.replace(out / "resume.txt")
    print("Saved", name, flush=True)
    return out / name


def restore(path, env, args):
    # Only load archives produced in trusted runs. Resuming restarts episodes.
    meta = json.loads((path / "state.json").read_text())
    if (meta.get("protocol") != PROTOCOL or meta["source"] != SOURCE_SHA
            or digest(path / "sac.zip") != meta["model_sha256"]):
        raise ValueError("Incompatible checkpoint")
    if args.resume and (args.stage != meta["stage"] or env.num_envs != meta["num_envs"]):
        raise ValueError("Resume requires same stage and environment count")
    model = SAC.load(path / "sac.zip", env=env, device=args.device, seed=args.seed)
    if not isinstance(model.policy, AsymmetricPolicy):
        raise TypeError("Expected the D-VAT policy")
    replay = path.parent / "latest-replay.pkl"
    if not meta["replay"] or meta["replay_sha256"] != digest(replay):
        raise ValueError("Only the latest verified replay can be resumed")
    model.load_replay_buffer(replay)
    return model, meta["steps"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--stage", choices=STAGES, required=True)
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument("--smoke", action="store_true", help="four interactions and one update")
    budget.add_argument("--steps", type=int, help="additional transitions across workers")
    p.add_argument("--resume", type=Path, help="latest trusted Official-C2 checkpoint folder")
    p.set_defaults(init_from=None)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=ENV_COUNT)
    p.add_argument("--checkpoint-every", type=int, default=100000)
    p.add_argument("--save-replay", action="store_true", help="one replaceable replay slot, about 6.2 GiB")
    args = p.parse_args()
    if args.smoke:
        if args.resume:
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
    log = dict(vars(args), protocol=PROTOCOL, source_sha256=SOURCE_SHA, sac=params,
               official_revision=OFFICIAL_REVISION, torch=torch.__version__,
               gap=GAP, min_distance=D_MIN, max_distance=D_MAX, normal_reward_scale=SCALE,
               learn_steps=LEARN_STEPS, action_order=["wx", "wy", "wz", "t"],
               frame_order="oldest-first", bank_version="V5",horizon=800,episode_seconds=40,route_bank_sha256=digest(Path(__file__).parent/"scenes/train.npz"), curriculum=False, obstacle_reward=False)
    (out / "run.json").write_text(json.dumps(log, default=str, indent=2))
    workers = [partial(make_env, engine, out/f"sim-{i}", args.stage) for i in range(args.envs)]
    env = VecMonitor(SubprocVecEnv(workers, start_method="spawn"), str(out / "monitor.csv"),
                     info_keywords=("collision", "outside_boundary", "too_close", "too_far",
                                    "time_limit", "route_checkpoints_reached"))
    try:
        if args.resume:
            model, start = restore(args.resume, env, args)
        else:
            start = 0
            model = build(env, args.device, args.seed, pretrained=not args.smoke, **options)
        model.set_logger(configure(str(out), ["stdout", "csv"]))
        stride = model.train_freq.frequency * args.envs
        goal = start + math.ceil(args.steps / stride) * stride
        interval = math.ceil(args.checkpoint_every/stride) * stride
        with (out / "blocks.jsonl").open("x") as blocks:
            for total, n, reset, save in schedule(start, goal, stride, interval):
                before = 0 if reset else model.num_timesteps
                print("SAC learn", total-n, total, "reset", reset, flush=True)
                model.learn(n, reset_num_timesteps=reset, log_interval=5)
                if model.num_timesteps != before+n:
                    raise RuntimeError("SB3 rollout count mismatch")
                print(json.dumps(dict(steps=total, updates=model._n_updates,
                                      local_steps=model.num_timesteps, reset=reset)), file=blocks, flush=True)
                if not save:
                    continue
                if not all(torch.isfinite(t).all().item() for t in model.policy.parameters()):
                    raise FloatingPointError("Nonfinite policy parameters")
                saved = checkpoint(model, out, args.stage, args.save_replay, total)
        if args.smoke:
            if model._n_updates != 1:
                raise RuntimeError("Expected one SAC update")
            actor = load_actor(saved / "actor.pt", env, args.device)
            frames = env.reset()["rgb"][0]
            model.policy.set_training_mode(False)
            if not torch.allclose(torch.tensor(infer(actor, frames)),
                                  torch.tensor(infer(model.actor, frames)), atol=1e-6):
                raise RuntimeError("Actor reload mismatch")
            if not (frames.shape == (3, 3, 224, 224) and frames.max() > frames.min()):
                raise RuntimeError("Invalid Gazebo observation")
            if not torch.isfinite(model.log_ent_coef).all().item():
                raise FloatingPointError("Nonfinite entropy")
            print("Smoke passed. No performance estimate.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
