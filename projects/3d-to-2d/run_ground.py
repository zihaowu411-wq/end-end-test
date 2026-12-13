"""Train or evaluate the 3D-to-2D RGB policy using the shared CNN/LSTM architecture."""

import argparse
import csv
from functools import partial
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import numpy as np
import torch

from ground_tracking_env import GroundVehicleTracking
from scene import STAGE_DURATION_S
from tracking_env import GAMMA
from train import FollowingCNN, GAE_LAMBDA, Progress


def create_environment(directory, stage):
    return Monitor(GroundVehicleTracking(directory, stage),
                   info_keywords=("episode_valid_rate", "collision", "outside"))


def new_model(env, seed=17, device="cuda", rollout_steps=256, learning_rate=1e-4, batch_size=64):
    return RecurrentPPO(
        "CnnLstmPolicy", env, seed=seed, device=device,
        n_steps=rollout_steps, batch_size=batch_size, n_epochs=5, learning_rate=learning_rate,
        gamma=GAMMA, gae_lambda=GAE_LAMBDA, clip_range=0.2, ent_coef=0.005, target_kl=0.035,
        policy_kwargs={"features_extractor_class": FollowingCNN, "lstm_hidden_size": 96,
                       "net_arch": {"pi": [64], "vf": [64]}, "log_std_init": -1.15},
        verbose=1,
    )


def freeze_cnn(model):
    """Freeze the shared encoder only. Keep Adam state compatible with saved models."""
    policy = model.policy
    if not policy.share_features_extractor or policy.pi_features_extractor is not policy.vf_features_extractor:
        raise ValueError("Expected a shared actor/critic visual encoder")
    encoder = policy.features_extractor
    if not isinstance(encoder, FollowingCNN):
        raise ValueError("Expected FollowingCNN")
    encoder.requires_grad_(False)
    frozen = sum(p.numel() for p in encoder.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Frozen CNN parameters={frozen}, trainable parameters={trainable}", flush=True)


def train_model(args):
    factories=[partial(create_environment,args.output/f"sim-{i:02d}",args.stage)
               for i in range(args.environments)]
    env = DummyVecEnv(factories) if len(factories) == 1 else SubprocVecEnv(factories, start_method="spawn")
    try:
        if args.resume:
            model = RecurrentPPO.load(args.resume, env=env, device=args.device, seed=args.seed,
                                      n_steps=args.rollout_steps, learning_rate=args.learning_rate,
                                      batch_size=args.batch_size)
        else:
            model = new_model(env, args.seed, args.device, args.rollout_steps, args.learning_rate, args.batch_size)
        if args.freeze_cnn:
            freeze_cnn(model)
        print(f"start_steps={model.num_timesteps} device={model.device} batch_size={model.batch_size} "
              f"learning_rate={model.lr_schedule(1.0)} freeze_cnn={args.freeze_cnn}", flush=True)
        steps = args.updates * args.environments * args.rollout_steps
        model.learn(steps, callback=Progress(args.output), reset_num_timesteps=not args.resume)
        model.save(args.output/"final.zip")
    finally:
        env.close()


def evaluate_model(args):
    model = RecurrentPPO.load(args.model, device="cpu")
    env = GroundVehicleTracking(args.output/"sim", args.stage)
    results=[]
    try:
        if env.observation_space != model.observation_space or env.action_space != model.action_space:
            raise ValueError("Model observations or actions do not match this environment")
        with (args.output/"trace.csv").open("w",newline="") as trace:
            writer=None
            for seed in range(args.seed, args.seed+args.episodes):
                observation, _ = env.reset(seed=seed)
                state=None
                episode_start=np.ones(1,dtype=bool)
                total_reward=0.0
                visible_steps=0
                tunnel_steps=0
                while True:
                    action,state=model.predict(observation,state=state,episode_start=episode_start,
                                               deterministic=True)
                    episode_start[:]=False
                    observation,reward,terminated,truncated,info=env.step(action)
                    row={"seed":seed, "reward":reward, **info}
                    if writer is None:
                        writer=csv.DictWriter(trace,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    total_reward+=reward
                    visible_steps+=info["visible"]
                    tunnel_steps+=info["target_in_tunnel"]
                    if terminated or truncated:
                        break
                denominator=info.get("episode_clear_steps",env.duration)
                results.append(dict(seed=seed,return_=total_reward,valid=info["episode_valid_rate"],
                                    visible=visible_steps/denominator if denominator else None,collision=info["collision"],
                                    terminated=terminated,tunnel_steps=tunnel_steps))
        scored=[row for row in results if row["valid"] is not None]
        summary=dict(mean_valid=mean(row["valid"] for row in scored) if scored else None,
                     mean_visible=mean(row["visible"] for row in scored) if scored else None,
                     collisions=sum(row["collision"] for row in results),results=results)
        (args.output/"evaluation.json").write_text(json.dumps(summary,indent=2)+"\n")
    finally:
        env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subcommands=parser.add_subparsers(dest="mode",required=True)
    training=subcommands.add_parser("train")
    training.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    training.add_argument("--environments",type=int,default=8)
    training.add_argument("--updates",type=int,default=64)
    training.add_argument("--rollout-steps",type=int,default=256)
    training.add_argument("--learning-rate",type=float,default=1e-4)
    training.add_argument("--batch-size",type=int,default=64)
    training.add_argument("--freeze-cnn",action="store_true",
                          help="Freeze the shared CNN for this continuation only (requires --resume)")
    training.add_argument("--resume",type=Path)
    evaluation=subcommands.add_parser("evaluate")
    evaluation.add_argument("--model",type=Path,required=True)
    evaluation.add_argument("--episodes",type=int,default=20)
    for command in (training,evaluation):
        command.add_argument("--stage",type=int,choices=tuple(STAGE_DURATION_S),required=True)
        command.add_argument("--seed",type=int,default=17)
        command.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2 if args.mode=="train" else 1)
    torch.set_num_interop_threads(1)
    if args.mode=="train":
        if args.freeze_cnn and not args.resume:
            parser.error("--freeze-cnn requires a pretrained --resume checkpoint")
        if (min(args.environments,args.updates,args.rollout_steps)<1 or args.batch_size<2
                or (args.environments*args.rollout_steps)%args.batch_size):
            parser.error("Use positive counts and a batch size >= 2 that divides the rollout buffer")
    elif args.episodes<1:
        parser.error("Evaluation requires at least one episode")
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    (train_model if args.mode=="train" else evaluate_model)(args)
