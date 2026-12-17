# D-VAT-Official-C2 | 2026-12-17

This is a Gazebo C2 adaptation aligned to the published D-VAT source, not a rerun of the paper's original UE4 evaluation. The source used for this run is commit 4813da49c0c41e40d4321e7ee64640003592dfc2. Training ran from scratch for 1,048,608 transitions (six concurrent environments) with strict distance termination above 5.5 m, no obstacle-avoidance reward and no curriculum.

- Six checkpoints under training/ include the inference actor (actor.pt) and the associated full SAC checkpoint (sac.zip). Models use Git LFS: run git lfs pull after checking out the branch.
- Eight independent validation scenarios per checkpoint were used to select step 873,840. The selected weights are training/step-0000873840/actor.pt. The 100 frozen test scenes were not used for selection.
- paired-c2/report.json and episodes.jsonl hold the deterministic evaluation; paired.csv compares the 100 matched scenes against the frozen PPO reference. audit.json summarizes the comparison. Result: 4/100 formal successes, 13/100 safe route completions, 76/100 collisions, 38.83% full-horizon effective tracking and 96.08% effective tracking among executed frames.
- Training configuration and progress, selection data and the per-checkpoint validation outputs are included. SHA256SUMS verifies the original server artifact bytes (run sha256sum -c SHA256SUMS from this directory after downloading the LFS models).
- This archive excludes the transient simulator logs, generated simulation directories and latest replay buffer (6.64 GB). SAC checkpoints alone do not preserve the replay buffer for exact training continuation.
