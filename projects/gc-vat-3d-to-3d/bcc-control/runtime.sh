umask 077
R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
P="$R/src-bcc8/projects/gc-vat-3d-to-3d"
PY="$R/venv/bin/python"
export TMPDIR="$R/bcc-control/tmp" HOME="$R/bcc-control/home" XDG_RUNTIME_DIR="$R/bcc-control/xdg" XDG_CACHE_HOME="$R/bcc-control/cache" GZ_HOMEDIR="$R/bcc-control/home"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export LIBGL_ALWAYS_SOFTWARE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$R/bcc-control/home/torch" CUDA_CACHE_PATH="$R/bcc-control/cache/nv"
export PATH="$R/venv/bin:/usr/bin:/usr/local/bin:/bin:$PATH"
unset PYTHONHOME PYTHONPATH
ulimit -n 4096
cd "$P"

export GZ_DISCOVERY_MSG_PORT=17680 GZ_DISCOVERY_SRV_PORT=17681
