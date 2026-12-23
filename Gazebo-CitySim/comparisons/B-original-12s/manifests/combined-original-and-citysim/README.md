# Gazebo B experiments, 2026-12-21 / 22

Two independent simulation comparisons, not a real-flight or obstacle-recovery evaluation. Both use seed 17 for training and 100 paired holdout episodes for each method. Original Gazebo open field: PPO historical model vs official D-VAT adapted to Gazebo. CitySim: both methods trained anew for about 1.05 million steps, with 512 training, 48 selection and 100 independent test routes.

| Metric | Original PPO | Original D-VAT | CitySim PPO | CitySim D-VAT |
|---|---:|---:|---:|---:|
| Successful episodes (%) | 100 | 21 | 46 | 6 |
| Whole-episode effective tracking (%) | 100.00 | 64.87 | 79.69 | 62.63 |
| Visibility (%) | 100.00 | 93.76 | 90.48 | 92.28 |
| Full run without abnormal termination (%) | 100 | 72 | 99 | 80 |
| Collision (%) | 0 | 0 | 0 | 2 |
| Boundary violation (%) | 0 | 17 | 1 | 17 |
| Gap MAE (m) | .05307 | .47884 | .31824 | .39010 |
| Altitude MAE (m) | .18288 | .15043 | .32943 | .12552 |

Original formal results: [comparison](original-gazebo-b/benchmark-pair-audit/COMPARISON.json) and [pair audit](original-gazebo-b/benchmark-pair-audit/PAIR_AUDIT.json). The initial driver exited nonzero due to strict hashing of floating-point feedback. The separate audit retained all 100 identical commanded routes and matched initial poses to numerical precision; repeated scores agreed. Earlier logs are retained, not treated as the final benchmark.
CitySim formal results: [comparison](citysim-b/eval-formal/COMPARISON.json), [PPO selection](citysim-b/eval-formal/ppo-selection.json) and [D-VAT selection](citysim-b/eval-formal/dvat-selection.json). All 100 scenario identities and model hashes matched. Corrected driver attempt 2 and eval completed normally. Both CitySim final checkpoints were selected; original D-VAT selected step 699072, rather than using the final checkpoint automatically.
The two [replay videos](citysim-b/replay-b-paired-route0/) use the same first holdout route, 240 frames at 20 Hz; PPO 100% ETR and D-VAT 52.5% ETR, consistent with that episode's original results. This is a single illustration, not the 100-episode average.

The archive includes formal model checkpoints (D-VAT six sets each of SAC archive, actor and state; CitySim PPO six intermediate plus final; old frozen PPO), full training and benchmark records, frozen CitySim route banks, source/config and preflight records. Pilot weights and replay buffers are excluded; no credentials, environment caches, third-party map package or private plans. The source provenance refers to the existing public map asset and upstream revision; some paths are historical AutoDL paths. SHA256-INDEX.json records each of 558 archived files. The two methods differ in complete architecture; results are not an optimizer-only ablation. B tests tracking in an unobstructed region, not obstacle avoidance or geometric occlusion recovery. Error metrics use executed frames.
