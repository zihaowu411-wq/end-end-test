#!/bin/bash
export runroot="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export py=/opt/gazebo-visual-tracking/venv/bin/python
export root="$runroot/restored"
export baseB="$root/citysim-b"
export work="$root/citysim-source"
export src="$work/gazebo-occlusion-one-pillar/visual-tracking"
up="$root/repos/dvat-official-p72UTN5t"
exp="$root/original-gazebo-b/projects/d-vat-official-c2"
export PYTHONPATH="$baseB:$src:$work:$exp:$up/vendor"
export TORCH_HOME="$up/torch" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=0
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
umask 077


export V5="$runroot/v5"
