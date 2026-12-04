#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
sim="${ISAAC_SIM_PATH:-$HOME/isaacsim}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
source "$sim/setup_conda_env.sh"
export PATH="$root/.venv/bin:$PATH"
export PYTHONPATH="$root:$root/.venv/lib/python3.10/site-packages:$root/runtime/IsaacLab/source/isaaclab:$root/runtime/IsaacLab/source/isaaclab_rl:$sim/exts/omni.isaac.ml_archive/pip_prebundle:$PYTHONPATH"
export LD_PRELOAD="$sim/kit/libcarb.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$root/.venv/bin/python" "$@"
