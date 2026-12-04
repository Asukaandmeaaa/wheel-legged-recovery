#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

end_iteration=${1:-41800}
run_dir=${2:-runs/impedance_200ms_$(date +%Y%m%d_%H%M%S_%N)}
starting_bundle=runs/impedance_20261201/recovery_impedance.pt
mujoco_python="${MUJOCO_PYTHON:-$HOME/miniconda3/envs/mujoco/bin/python}"

mkdir "$run_dir"
./scripts/python.sh scripts/standing.py \
  --resume runs/lateral_replay_20261201/model_31800.pt \
  --impedance-from "$starting_bundle" \
  --iterations "$end_iteration" --num-envs 256 --num-steps-per-env 4 \
  --strong-push --high-impulse --turn-push --lateral-catch --lateral-replay \
  --planted-stance --randomize-friction --push-ceiling 800 --push-duration-s 0.20 \
  --warmup 31900 --actor-schedule-start 31900 --actor-hold-iterations 0 --actor-lr-scale 0.05 \
  --save-interval 500 --log-interval 50 \
  --output "$run_dir"

trained_bundle="$run_dir/recovery_${end_iteration}.pt"
"$mujoco_python" scripts/getup_reference.py --pack "$starting_bundle" \
  --standing-checkpoint "$run_dir/model_${end_iteration}.pt" --output "$trained_bundle"

evaluate() {
  "$mujoco_python" scripts/evaluate_recovery_mujoco.py --checkpoint "$1" \
    --forces 800 --duration 0.20 --shape square --friction 0.8 \
    --directions 32 --offset-deg 4.130618 --seconds 8 --output "$run_dir/$2.json"
}
evaluate runs/lateral_replay_20261201/recovery_31800.pt eval_original_31800
evaluate "$starting_bundle" eval_impedance_31800
evaluate "$trained_bundle" "eval_trained_${end_iteration}"
