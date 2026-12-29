export R=/root/autodl-tmp/V6-224-S12-20261229
cd "$R";export runroot=$R baseB=$R/gazebo work=$R/assets src=$R/gazebo/gazebo-occlusion-one-pillar/visual-tracking
export py=/opt/gazebo-visual-tracking/venv/bin/python
export PYTHONPATH=$R:$R/v6:$R/dv:$baseB:$src:$R/lib:$R/lib/vendor
export TORCH_HOME="$R/lib/torch" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=0
