# CitySim V5 B-stage (40 s) environment archive

Unarmed, non-contact academic Gazebo simulation. This directory contains the actual fixed V5 environment used in the ongoing D-VAT B-stage run, archived on 2026-12-24 Beijing time. It supersedes the static V4 preview, not the historical 15-second experiments. The original pre-training README and initial experiment plan are preserved as historical documents.

## Environment and data
- Episode horizon: 800 interactions / 40 s, 20 Hz, 224 x 224 RGB, 90-degree FoV, three stacked frames. B-stage only.
- 4,096 training routes and 128 validation routes, 48 combinations (six horizontal motion types, two speed patterns, four height profiles). The original V4 100-route holdout remains frozen (32 combinations). Each route has 801 sampled poses.
- `scenes/MANIFEST.json` and `checks/V5-SHA256SUMS` identify the exact data and source used. Train, validation and holdout SHA256 values match the running server.
- `checks/clearance.csv`, `checks/holdout_refined.json` and probe records are static-geometry and limited simulator checks, not a policy safety guarantee.
- `plots/share/` includes the six-route visuals and planning document; generated map/template SDF files in `checks/map-sim/` are reference snapshots, not bundled third-party meshes.

## Source and dependencies
- `parity_city.py`, `native_train.py`, `dvat/`, `evaluate_v5.py`, `score_v5.py`, and the exact 100-validation-route variants are archived unchanged. Original `env_v5.sh` and run scripts preserve the server layout; do not launch a new job over an active output directory.
- `generate.py`, `validate.py`, `refine.py`, `select_routes.py`, `tools/` and `plots/` retain the V5 generation and audit sources. Compiled binaries and fonts are not distributed; build the C++ tools and supply a suitable installed font when regenerating figures. Published route banks do not require regenerating the geometry.
- Existing CitySim base and original reusable simulator code: [Gazebo B archive](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383/projects/gazebo-b-citysim-20261222).
- Existing official-aligned D-VAT and V4 bank: [prior experiment archive](https://github.com/zihaowu411-wq/end-end-test/tree/97cff2b158163d693a6d9cbc3b9a9afaf19e697f/projects/citysim-dvat-parity-diverse-20261223).
- The archived server layout expected by `env_v5.sh` is described in `README.original.md`. Its ADIR environment uses the prior archive's citysim-b, citysim-source, original-gazebo-b, and existing Gazebo assets, plus the D-VAT vendored dependencies, Python 3.10 and SciPy 1.15.3. The exact paper-score helper is included as `metrics_lib.py` (the unchanged score scripts expect it under ADIR). The original upstream source is [D-VAT](https://github.com/isarlab-department-engineering/d-vat/tree/b08161a6e169da635aa9aa33058dd4d4c81b6990).
- Reproduce on a separate instance by restoring the previously provisioned Gazebo environment and referenced assets and setting the archived server paths / dependency locations to match that instance. The source archive is not a standalone server image. Raw third-party CitySim buildings/vehicles/material files, dependency wheels, binaries, credentials, active training logs, checkpoints and replay buffers are intentionally excluded. No training is started by downloading this archive.

## Verification
`sha256sum -c checks/V5-SHA256SUMS` verifies the original immutable V5 route banks and code. The additional archive manifest records each published file size and SHA256.
