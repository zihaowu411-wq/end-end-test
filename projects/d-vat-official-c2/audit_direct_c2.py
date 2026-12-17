"""Recompute the paired C2 results from JSON, without loading any weights."""
import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median

from dvat.archive import digest, reference
from dvat.metrics import paired, score, summarize
from direct_c2 import rank, TARGET, VALIDATION, SAVE_EVERY
from dvat.config import PROTOCOL, D_MIN, D_MAX, SCALE, OFFICIAL_REVISION, SAC_PARAMS
from dvat.physics import distance_event


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def diagnostics(rows):
    nframes = sum(e["steps"] for e in rows)
    valid = sum(round(e["valid"]*e["horizon_steps"]) for e in rows)
    visible = sum(round(e["visible"]*e["horizon_steps"]) for e in rows)
    completed = [e for e in rows if e["safe_full_route"]]
    return dict(summarize(rows), executed_frames=nframes, valid_frames=valid, visible_frames=visible,
                executed_valid_rate=valid/nframes, executed_visible_rate=visible/nframes,
                mean_horizon_fraction=mean(e["steps"]/e["horizon_steps"] for e in rows),
                median_flight_s=median(e["end_time_s"] for e in rows),
                checkpoint_counts=dict(sorted(Counter(e["route_checkpoints_reached"] for e in rows).items())),
                collision_median_time_s=median([e["end_time_s"] for e in rows if e["collision"]] or [0]),
                completion_passed_95=sum(e["valid"]>=.95 for e in completed),
                completion_passed_4=sum(e["route_checkpoints_reached"]==4 for e in completed),
                completion_missed_4_only=[e["seed"] for e in completed
                                          if e["valid"]>=.95 and e["route_checkpoints_reached"]<4],
                completion_missed_95_only=[e["seed"] for e in completed
                                           if e["valid"]<.95 and e["route_checkpoints_reached"]==4],
                completion_missed_both=[e["seed"] for e in completed
                                        if e["valid"]<.95 and e["route_checkpoints_reached"]<4])


def audit(run, out):
    check(read(run/"status.json")["stage"] == "complete", "Study incomplete")
    plan, cfg = read(run/"plan.json"), read(run/"training/run.json")
    check(not plan["curriculum"] and cfg["stage"] == "C2" and not cfg["smoke"]
          and cfg["resume"] is None and cfg["init_from"] is None, "Unexpected initialization")
    check(plan["protocol"] == cfg["protocol"] == PROTOCOL
          and plan["official_revision"] == cfg["official_revision"] == OFFICIAL_REVISION
          and plan["normal_reward_scale"] == cfg["normal_reward_scale"] == SCALE
          and plan["max_distance_m"] == cfg["max_distance"] == D_MAX
          and plan["min_distance_m"] == cfg["min_distance"] == D_MIN
          and not cfg["obstacle_reward"] and not plan["obstacle_reward"]
          and cfg["sac"] == SAC_PARAMS, "Configuration drift")
    candidates, selected = read(run/"candidates.json"), read(run/"selection.json")
    check([e["steps"] for e in candidates] == list(range(SAVE_EVERY, TARGET+1, SAVE_EVERY)),
          "Missing checkpoint")
    for c in candidates:
        name = f"step-{c['steps']:010d}"
        report = read(run/f"validation-{name}/report.json")
        check([r["seed"] for r in report["results"]] == VALIDATION, "Validation panel")
        stats = summarize(report["results"])
        check(c["sha256"] == report["actor_sha256"], "Validation actor hash")
        check(all(c[k] == stats[k] for k in ("successes","valid_rate","visible_rate","safe_full_routes")),
              "Validation ranking data")
        state = read(run/"training"/name/"state.json")
        check(state["steps"] == c["steps"] and state["stage"] == "C2", "Training metadata")
    check(selected == max(candidates, key=rank), "Model selection changed")
    test = read(run/"paired-c2/report.json")
    actor = run/"actor.pt"
    if not actor.exists():
        actor = run/"training"/f"step-{selected['steps']:010d}"/"actor.pt"
    check(test["actor_sha256"] == selected["sha256"] == digest(actor), "Selected actor hash")
    rows = test["results"]
    records = [json.loads(line) for line in (run/"paired-c2/episodes.jsonl").read_text().splitlines()]
    check(records == rows, "JSONL mismatch")
    old = reference()["results"]
    check(test["paired_vs_ppo173"] == paired(rows, old), "Paired result mismatch")
    for x in rows:
        check(distance_event(x["reward_distance_m"]) == x["distance_event"], "Distance event")
        check(score(x).items() <= x.items(), f"Score mismatch for {x['seed']}")
        check(0 < x["steps"] <= x["horizon_steps"] and
              0 <= x["valid"] <= x["visible"] <= x["steps"]/x["horizon_steps"] + 1e-9,
              "Frame accounting")
        for key in ("valid", "visible"):
            value = x[key]*x["horizon_steps"]
            check(math.isclose(value, round(value), abs_tol=1e-8), "Nonintegral frame count")
    check(summarize(rows).items() <= test.items(), "Summary mismatch")
    summary = dict(all=diagnostics(rows), by_route={k: diagnostics([x for x in rows if x["route_mode"]==k])
                                                   for k in ("weave", "figure-eight")},
                   ppo=diagnostics(old), paired=test["paired_vs_ppo173"])
    out.mkdir(parents=True, exist_ok=True)
    (out/"audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2), encoding="utf-8")
    columns = ("success_at_95_percent", "valid", "visible", "steps", "route_checkpoints_reached",
               "end_reason", "end_time_s", "gap_mae", "altitude_mae_m")
    with (out/"paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","route","horizon_steps"]+[m+"_"+k for m in ("dvat","ppo") for k in columns])
        for new, ref in zip(rows, old):
            writer.writerow([new["seed"],new["route_mode"],new["horizon_steps"]]+
                            [e[k] for e in (new, ref) for k in columns])
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit(a.run, a.output)
