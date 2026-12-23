"""Deterministic RGB-only C2 evaluation. The frozen panel requires --reference-panel."""
import argparse
from pathlib import Path
from statistics import mean
import json

from dvat.archive import digest, reference, unpack
from dvat.config import FIRST_SEED, LAST_SEED, GAP, SOURCE_SHA, PROTOCOL, D_MIN, D_MAX
from dvat.environment import make_env
from dvat.metrics import paired, score, summarize
from dvat.policy import infer, load_actor


def episode(env, actor, seed):
    obs, previous = env.reset(seed=seed)
    duration = env.duration
    trace, crossings, recovered, regained = [], [], [], []
    lost = seen = None
    count = 0
    for _ in range(duration):
        obs, r, done, trunc, info = env.step(infer(actor, obs["rgb"]))
        trace.append(dict(info, reward=r))
        if previous["visible"] and not info["visible"] and info["occluded"]:
            lost, seen = info["time"], None
            count += 1
        if lost is not None and seen is None and info["visible"]:
            seen = info["time"]
            recovered.append(seen-lost)
        if seen is not None and info["valid"]:
            regained.append(info["time"]-lost)
            lost = seen = None
        if info["target_crossing"]:
            crossings.append(dict(time_s=info["time"], altitude_m=info["target_z"],
                                  vertical_speed_mps=info["target_vz"]))
        previous = info
        if done or trunc:
            break
    row = dict(seed=seed, steps=len(trace), horizon_steps=duration, episode_duration_steps=duration,
               route_checkpoints_reached=int(info["route_checkpoints_reached"]),
               route_mode=info["route_mode"], target_crossings=crossings,
               target_first_crossing_direction=int(info["target_first_crossing_direction"]),
               return_=sum(x["reward"] for x in trace),
               valid=sum(bool(x["valid"]) for x in trace)/duration,
               visible=sum(bool(x["visible"]) for x in trace)/duration,
               gap_mae=mean(abs(x["distance"]-GAP) for x in trace),
               altitude_mae_m=mean(abs(x["z"]-x["target_z"]) for x in trace),
               final_altitude_m=info["z"], end_time_s=info["time"],
               min_target_clearance_m=min(x["target_clearance_m"] for x in trace),
               min_pursuer_clearance_m=min(x["pillar_clearance_m"] for x in trace),
               occlusion_events=count, reacquired=len(recovered), recovery_times_s=recovered,
               gap_recovery_times_s=regained, collision=bool(info["collision"]),
               distance_event=info["distance_event"], outside_boundary=info["outside_boundary"],
               reward_distance_m=info["reward_distance_m"],
               ended_early=bool(done and not info["time_limit"]))
    row.update(score(row))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--reference-panel", action="store_true")
    p.add_argument("--first-seed", type=int, default=81000)
    p.add_argument("--episodes", type=int, default=4)
    args = p.parse_args()
    seeds = range(args.first_seed, args.first_seed+args.episodes)
    if args.reference_panel:
        seeds = range(FIRST_SEED, LAST_SEED+1)
    elif not seeds or any(FIRST_SEED <= seed <= LAST_SEED for seed in seeds):
        p.error("Use positive episode counts and separate validation seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    engine = unpack(args.output)
    env = make_env(engine, args.output / "sim", "C2")
    rows = []
    try:
        actor = load_actor(args.actor, env, args.device)
        with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as f:
            for seed in seeds:
                row = episode(env, actor, seed)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(seed, row["end_reason"], row["valid"], flush=True)
    finally:
        env.close()
    routes = {mode: summarize([x for x in rows if x["route_mode"] == mode])
              for mode in sorted({x["route_mode"] for x in rows})}
    report = dict(summarize(rows), routes=routes, results=rows, deterministic=True,
                  actor_sha256=digest(args.actor), source_sha256=SOURCE_SHA,
                  reference_panel=args.reference_panel, stage="C2", algorithm=PROTOCOL,
                  min_distance_m=D_MIN, max_distance_m=D_MAX)
    if args.reference_panel:
        report["paired_vs_ppo173"] = paired(rows, reference()["results"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
