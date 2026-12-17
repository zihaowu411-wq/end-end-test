"""Run the no-curriculum study in a NEW server output directory."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

from dvat.archive import digest, reference, verify
from dvat.config import (ROOT, SOURCE, SOURCE_SHA, SAC_PARAMS, ENV_COUNT, PROTOCOL,
                         OFFICIAL_REVISION, SCALE, D_MIN, D_MAX, GAP, LEARN_STEPS)

# Same C2 step allocation as 512 x 8 x 256 in the reference experiment.
BUDGET = 1_048_576
STRIDE = ENV_COUNT * SAC_PARAMS["train_freq"]
TARGET = ((BUDGET + STRIDE - 1)//STRIDE)*STRIDE
SAVE_EVERY = TARGET//6
VALIDATION = list(range(81000, 81008))


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def rank(row):
    # Lexicographic tie break determined before any reference results are used.
    return (row["successes"], row["valid_rate"], row["safe_full_routes"],
            row["visible_rate"], -row["steps"])


def run(out):
    verify(SOURCE, SOURCE_SHA)
    reference()  # fail fast if the frozen report is missing
    if shutil.disk_usage(out).free < 18 * 1024**3:
        raise RuntimeError("Need 18 GiB free: six SAC/actor snapshots and atomic replacement of latest replay")
    plan = dict(start=now(), protocol=PROTOCOL, curriculum=False, obstacle_reward=False,
                official_revision=OFFICIAL_REVISION, gap_m=GAP,
                normal_reward_scale=SCALE, min_distance_m=D_MIN, max_distance_m=D_MAX,
                block_steps=LEARN_STEPS, rolling_replay=True,
                reference_source_sha256=SOURCE_SHA, seed=17, envs=ENV_COUNT,
                requested_steps=BUDGET, effective_steps=TARGET, save_every=SAVE_EVERY,
                validation_seeds=VALIDATION, learning="SAC with ImageNet ResNet18",
                selection="successes, valid_rate, safe_full_routes, visible_rate, earlier step",
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                 text=True).strip())
    dump(out / "plan.json", plan)

    def execute(label, *args):
        cmd = [sys.executable, "-u", *map(str, args)]
        dump(out / "status.json", dict(stage=label, started=now(), command=cmd))
        print(now(), label, *cmd, flush=True)
        with (out / f"{label}.log").open("x") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

    train = out / "training"
    execute("train", "train.py", "--stage", "C2", "--envs", ENV_COUNT,
            "--steps", BUDGET, "--checkpoint-every", SAVE_EVERY, "--save-replay",
            "--seed", 17, "--device", "cuda", "--output", train)
    candidates = []
    for step in range(SAVE_EVERY, TARGET+1, SAVE_EVERY):
        name = f"step-{step:010d}"
        actor = train / name / "actor.pt"
        report = out / ("validation-" + name)
        execute(report.name, "evaluate.py", "--actor", actor, "--first-seed", VALIDATION[0],
                "--episodes", len(VALIDATION), "--output", report)
        result = json.loads((report / "report.json").read_text())
        if [row["seed"] for row in result["results"]] != VALIDATION:
            raise ValueError("Validation seeds changed")
        candidates.append(dict(steps=step, path=str(actor), sha256=digest(actor),
                               **{key: result[key] for key in ("successes", "valid_rate",
                                                              "safe_full_routes", "visible_rate")}))
        dump(out / "candidates.json", candidates)
    best = max(candidates, key=rank)
    dump(out / "selection.json", best)
    final = out / "paired-c2"
    execute("paired-c2", "evaluate.py", "--actor", best["path"], "--reference-panel",
            "--output", final)
    finalize(out)
    execute_audit = [sys.executable, "-u", "audit_direct_c2.py", str(out), "--output", str(out)]
    with (out / "audit.log").open("x") as log:
        subprocess.run(execute_audit, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(now(), "verified", out / "audit.json", flush=True)


def finalize(out):
    """Publish status from the completed report without running any more episodes."""
    best = json.loads((out / "selection.json").read_text())
    report = json.loads((out / "paired-c2/report.json").read_text())
    if (report["actor_sha256"] != best["sha256"] or report["episodes"] != 100
            or report["stage"] != "C2" or not report["reference_panel"]
            or [row["seed"] for row in report["results"]] != list(range(28400, 28500))):
        raise ValueError("Incomplete or mismatched evaluation")
    summary = {k: v for k, v in report.items() if k not in ("results", "stage")}
    summary.update(stage="complete", task_stage=report["stage"], finished=now(), actor=best)
    dump(out / "status.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    try:
        run(path)
    except BaseException as exc:
        dump(path / "failure.json", dict(failed=now(), detail=str(exc)))
        raise
