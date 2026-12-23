# Ground tracking | 2026-12-14

Use stage2A-256/final.zip for RGB tracking through short tunnels.
It continues stage1-384/final.zip for 256 updates (524288 additional steps).
Stage 1 was trained for 256 updates and continued for 128 with heading alignment.
Stage 2A passed 100/100 evaluation episodes with 156/156 recoveries.
The two extra scenarios in supplement are separate from the 100 episodes.
Their corridors.py files replace the project module only in an isolated evaluation copy.

The stage2N directories contain earlier experiments. Where available, best.zip is the
original selection and final.zip is the last update. For historical runs, overlay any
source-overrides files on the project in a separate copy before use. Archived JSON
retains the original server paths for provenance. Supply local checkpoint paths when
replaying elsewhere. The holdout traces are gzip-compressed CSV files at 20 Hz.
Verify files with sha256sum -c SHA256SUMS from this directory.
