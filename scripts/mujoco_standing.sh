#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
exec "${MUJOCO_PYTHON:-$HOME/miniconda3/envs/mujoco/bin/python}" "$root/scripts/mujoco_standing.py" "$@"
