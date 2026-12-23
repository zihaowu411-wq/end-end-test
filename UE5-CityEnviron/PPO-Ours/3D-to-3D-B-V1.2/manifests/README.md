# UE5 CityEnviron: Stage B half-budget pilot

This snapshot records the seed-17 Stage B simulation pilot. It is an experiment, **not an accepted Stage B policy**.

- 256 PPO updates, 2,048 interactions per update, 524,288 interactions total.
- Screened every 32 updates using the same 16 fixed scenes. Rounds 32–224: 0/16 success at each screen. Round 256: 1/16 success, 36.07% mean effective tracking, 60.73% visibility, zero collisions and boundary violations.
- Candidate review was paused at 14/32 episodes on its first candidate (round 32). The partial JSONL is not a completed review. No model was locked and no independent acceptance was run (threshold: at least 19/20). Stages C1–C3 were not started.
- The 12-second MP4 is a new 20 Hz, 256 × 144 onboard replay on AutoDL of the single successful screen scene, using the round-256 checkpoint and the original scene seed. Both runs scored 240/240 effective steps. It is not the original recorded footage, a representative sample, or evidence of acceptance.

## Contents

- `source/projects/ue5-3d-to-3d/pilot/`: exact archived training/evaluation source, including the checkpoint serialization fix and launcher. Executed archive commit: `8b88dd071cc9538a534756d5309801990ff928f3`; exact simulator integration sources are adjacent under `simulation/`. The experiment branch was based on public deployment commit `d466da199e526cd744dbf2989ca144531e4cf2b1`.
- `reports/cityenviron-b-open-half-pilot-seed17-run-2/`: update/episode logs, eight screen summaries and per-episode records, partial review, and 32 checkpoints at intervals of 8 updates. Each checkpoint includes weights and Adam state, plus a separate RNG snapshot and metadata. This is not an exact UE-world resume snapshot.
- `reports/cityenviron-b-r256-replay-310000033/`: MP4 and original/replayed metrics, including the checkpoint digest.
- Other report folders contain the scene ledger, sampled clearance geometry, selected preflight checks, environment version pins, and the historical execution permit and technical-retry record.
- `manifest.json`: original paths relative to this directory, file lengths and SHA-256 values. Model and RNG files use Git LFS; obtain the actual objects before verifying the manifest.

The frozen UE5 CityEnviron Linux v1.1.0 map, vendor SDK/wheels, extracted X3 binary, and local environments are not redistributed. Obtain the official release and matching SDK independently. `runtime/x3-visual-probe-scripts/convert_original_x3.py` records the red X3 conversion from the original grid mesh. The published launcher records the executed AutoDL layout; configure the original asset and runtime layout from the archived files before using it on a different machine. No credentials, private planning files, or full map archives are included.

