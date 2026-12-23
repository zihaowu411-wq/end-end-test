# CitySim B: D-VAT official-configuration reproduction and diverse synthetic scenarios

## Scope and status

This is an unarmed, non-contact academic simulation experiment; no real flight or deployment. The formal 15-second D-VAT B run and its frozen-model evaluations completed on 2026-12-23 (UTC+8). New 15-second and 40-second diverse scenario banks are **static offline data only**; no model has been trained or evaluated on them. Earlier experiments remain unchanged.

- Original article: https://arxiv.org/abs/2308.16874
- Upstream source revision: https://github.com/isarlab-department-engineering/d-vat/tree/b08161a6e169da635aa9aa33058dd4d4c81b6990
- Earlier CitySim B archive: commit 9f12897c9738ede58be033af696e4f4968e01383 in this repository.
- Formal run: 1,048,560 interactions, 21,635 SAC updates, 6 parallel simulation instances, seed 17, max 15 s per episode; final model frozen before testing. 224 x 224 images, 90-degree horizontal FoV, three stacked RGB frames and upstream input layout.
- This is Gazebo CitySim adaptation, not an exact reproduction of the original UE setup. Task following distance, rendering synchronization, episode budget and runtime versions differ. B is not an obstacle avoidance benchmark.

## Historical 12-second, 100 independent scenes

| Metric | Prior D-VAT | New D-VAT | Self-developed PPO |
|---|---:|---:|---:|
| Success | 6% | 39% | 46% |
| Effective tracking frame fraction | 62.63% | 85.90% | 79.69% |
| Target-visible fraction | 92.28% | 96.70% | 90.48% |
| Full episode without abnormal termination | 80% | 77% | 99% |
| Distance MAE (m) | 0.390 | 0.250 | 0.318 |
| Altitude MAE (m) | 0.126 | 0.116 | 0.329 |
| Collision episodes | 2 | 15 | 0 |
| Boundary episodes | 17 | 8 | 1 |
| Ptheta | 0.5796 | 0.7567 | 0.6938 |
| Pphi | 0.4986 | 0.7862 | 0.7136 |
| Prho | 0.3772 | 0.5436 | 0.5152 |
| Pc | 0.4851 | 0.6955 | 0.6409 |

Prior and new methods use the same historical route identities but different camera configurations; this is a descriptive comparison, not strict single-variable causal evidence. Paper metrics are task-adapted (2 m) and planned-frame denominators, with missing frames scored zero. On the new independent 15-second test bank (100 scenes), new D-VAT achieved 30% success, 78.09% ETR, 89.68% visibility, 65% full episode without abnormal termination, distance MAE 0.288 m, altitude MAE 0.132 m. These results are separate from the historical 12-second test.

## Archived contents

- `dvat/`, top-level Python and shell files, protocol/configuration and generated simulator world/template: source adaptations and evaluation/data preparation code; scripts retain archived server-relative prerequisites.
- `formal/`: six checkpoints (model zip, actor state and checkpoint metadata), training configuration, monitoring and progress logs. Checkpoint binaries are Git LFS objects.
- `eval15-final/`, `eval12-final/`, `paper12-final/`, `PAPER12_SCORES.json`: independent 15-second, historical 12-second and frozen paper-score replay results; per-route traces and data identity are retained.
- `video-route0-new/`: 12-second actual simulation RGB video and verified replay metadata (single successful scene, not aggregate).
- `scenes/`: the original independent 15-second data used in the completed formal run.
- `scenes-diverse-v2/`, `scenes-diverse-v3/`: new static 15-second banks (24 and 32 motion combinations), not used in training. V3 explicitly includes straight, small turn, large turn and smooth curves, two speed modes and four height profiles.
- `scenes-diverse-v4-40s-global/`: 40-second static four-record preview and separate complete 512/48/100 bank, 32 combinations. Independent seeds/records, nine virtual map anchors, 801 sampled poses each. Longer routes are not necessarily geographically disjoint. The static sample and midpoint geometry checks do not certify continuous or dynamic collision safety.
- `figures-diverse-v3/`, `figures-diverse-v4-40s-preview/`: 4K path charts and CitySim geometric map overlays (not simulator screenshots).
- `ARCHIVE_MANIFEST.json`: per-file SHA-256 and byte size; private chat references redacted in exported configs.

## Exclusions and dependencies

The 9.03 GB replay buffer, duplicate smoke model/temporary runtime files, local dependency binaries, caches, PIDs and raw third-party map assets are not published. The removed replay buffer is needed for exact training resume; weights suffice for frozen inference. Original project and map prerequisites remain in the prior archive and separate server/local asset bundles. Do not interpret the code archive as a self-contained reinstall. No credentials are included. C1/C2 remain paused.

