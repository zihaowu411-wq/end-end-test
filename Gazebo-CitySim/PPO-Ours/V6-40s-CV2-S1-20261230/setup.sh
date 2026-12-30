export CITYSIM_PYTHON=/opt/gazebo-visual-tracking/venv/bin/python
cd "$(dirname "${BASH_SOURCE[0]}")" || return 1
source ./fast.sh
export PYTHONPATH="$PYTHONPATH:/opt/citysim-rl/lib:/opt/citysim-rl/lib/vendor"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
export NVIDIA_TF32_OVERRIDE=0
