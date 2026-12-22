# D-VAT-Official-C2 (Gazebo simulation)

This separate study adapts the [authors' implementation](https://github.com/isarlab-department-engineering/d-vat/tree/b08161a6e169da635aa9aa33058dd4d4c81b6990)
to the archived C2 experiment. It is **not** a reproduction of Unreal's world or
the paper's reported metrics. Neither the previous D-VAT experiment nor the PPO
code is imported as a policy. No curriculum, transfer from a tracking policy,
clearance term, collision bonus/penalty, or PPO reward.

## Source mapping and deliberate differences

* Upstream `run_code.py` and `models/`: asymmetric SAC, six environments,
  train frequency eight vector steps, batch 64, buffer 10,000, one gradient
  update per rollout after warm-up. See `dvat/config.py` for SB3 settings.
  Each upstream 10,000-step learn call resets the local time and warm-up;
  it rounds to 10,032 transitions. Checkpoint splits inside such a block do
  not add a reset. Optimizers, replay and networks survive block boundaries.
* One trainable ImageNet ResNet-18 shared across three frames, stacked oldest
  to newest and initially replicated; concatenate three 512-vectors, use
  three 512-wide actor layers. Each of two 512/512 Q functions receives the
  body-frame relative position, velocity, acceleration and the normalized
  four-dimensional SAC action. The deployed RGB actor alone unscales its
  tanh output to [-4,4]. No relative state enters that actor.
* Upstream `UnrealTrackingEnv.py`: environment actions are (wx,wy,wz,t);
  physical thrust is (5t+20.2)/2, effort uses (wx,wy,wz,t-0.98). The normal
  reward uses the geometric mean of clipped longitudinal and angular scores
  minus the two saturating penalties (0.4 each), all times 400/800. This
  factor is fixed even when the C2 route horizon varies. The strict distance
  terminal is **d < 0.3 or d > 5.5 m**, measured at the integrated state.
  It overrides normal reward with -10/(400/800) = -20; equality is allowed.
  Upstream uses 3 m instead of 5.5 m; C2 requires a 2 m desired gap rather
  than the upstream environment's 0.5 m.
* Same rigid-body motion equation, integrated in closed form at 20 Hz under
  constant commands instead of calling odeint. Keep C2 relative target
  derivatives from the scripted trajectory, world geometry, sensor and
  horizon. Use synchronized Gazebo RGB 256x144 in true CHW (not Unreal's
  color conversion, raw reshape, stale tracker pose or reset randomization).
  Start immediately on mixed C2. The legacy constructor's reward token only
  validates the gap; the legacy step/reward functions are not invoked.
* C2 collision and outside-boundary events terminate the episode, without
  adding a shaping term or changing the reward. The primary reporting label
  prioritizes collision, altitude, horizontal boundary, distance then route
  completion. A concurrent distance breach still gets the distance terminal
  reward and is counted independently. Failures count in the denominator.
  Success needs a safe full route, four crossings, and at least 95% valid
  tracking frames over the full planned duration.

## Run from this directory

Use a Linux Python 3.10 environment with Gazebo Harmonic, its Python
bindings, compatible CUDA wheels and `requirements.txt`. Keep the sibling
`../3d-to-3d` archive and reference report; their SHA-256s are verified.
Use a fresh output directory for every command and keep 18 GiB free.

```sh
python -m pytest -q tests
python -u train.py --stage C2 --smoke --output /path/to/new-smoke
python -u evaluate.py --actor /path/to/new-smoke/step-0000000004/actor.pt --first-seed 82000 --episodes 2 --output /path/to/new-eval
python -u direct_c2.py --output /path/to/new-study
```

The smoke changes training settings only to force a single update and tests
an actor reload; it is not a performance estimate. The direct entry point
starts from scratch with ImageNet features and seed 17, requesting 1,048,576
transitions (1,048,608 with full 48-transition rollouts). It saves six
snapshots spaced 174,768 steps apart and rotates one verified replay slot.
Use `training/blocks.jsonl` for global progress, not SB3's local clock.
Resume only trusted local checkpoints with matching metadata and latest
replay; simulator episodes restart. The normal study is not a resume.

Choose on independent seeds 81000-81007, sorting by successes, valid rate,
safe completions, visibility then earlier checkpoint. Evaluate the selected
RGB actor once on frozen seeds 28400-28499 and compare with PPO round 173.
Require `audit.json`, `paired.csv`, and no `failure.json` before quoting
results. The audit may be re-run with
`python audit_direct_c2.py /path/to/new-study --output /path/to/audit`.
