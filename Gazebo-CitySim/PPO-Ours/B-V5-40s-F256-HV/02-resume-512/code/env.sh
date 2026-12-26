source /opt/citysim-rl/setup.sh
export runroot="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export baseB="$runroot/gazebo" work="$runroot/assets"
export src="$baseB/gazebo-occlusion-one-pillar/visual-tracking"
export PYTHONPATH="$runroot:$baseB:$src:$CITYSIM_ROOT/lib:$CITYSIM_ROOT/lib/vendor"
cd "$runroot"
