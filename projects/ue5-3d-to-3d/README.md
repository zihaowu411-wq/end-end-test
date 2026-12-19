# Project AirSim CityEnviron simulator probe

An isolated, simulation-only diagnostic for dual pose-controlled objects,
manually stepped simulation time and timestamp-checked onboard RGB. This is
not a training program, a passed experiment gate or a route approval.

Use [official Project AirSim v1.1.0 Linux CityEnviron assets](https://github.com/iamaisim/ProjectAirSim/releases/expanded_assets/v1.1.0).
Verify both adjacent zip volumes with configs/cityenviron-linux-1.1.0.sha256
before extracting the first volume. Keep assets and run outputs outside Git.
Launch the packaged Linux script with -RenderOffScreen (not -nullrhi),
unique -topicsport and -servicesport, and simulator-only local connectivity.

Install projectairsim==1.1.0 in an isolated Python environment. With the
simulator running, from this directory run:

    timeout --kill-after=5s 60s python -B -m simulation.preflight smoke --output /path/to/new-probe

For measured probe positions and non-default instances, see --help. The
command retains camera evidence and checks strict 50 ms clock and pose
agreement. Default coordinates are examples, not validated city routes.
Geometry, map partitioning, and performance require separate verification.
