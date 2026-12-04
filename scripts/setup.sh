#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
sim="${ISAAC_SIM_PATH:-$HOME/isaacsim}"
test -r "$sim/setup_conda_env.sh" || { echo "Isaac Sim 4.5 runtime missing: $sim" >&2; exit 1; }
/usr/bin/python3.10 -m venv "$root/.venv"
"$root/.venv/bin/python" -m pip install --no-deps -r "$root/requirements.txt"
"$root/scripts/python.sh" -c 'import torch; from isaaclab.app import AppLauncher; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
