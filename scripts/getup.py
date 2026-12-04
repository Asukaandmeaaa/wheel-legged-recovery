"""Train one deployable robot get-up and push-recovery policy from the standing actor."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "references/go2w-supermimic"))
parser = argparse.ArgumentParser(description=__doc__)
source = parser.add_mutually_exclusive_group()
source.add_argument("--base", type=Path, default=ROOT / "runs/turn_push_92k_s42/model_78000.pt")
source.add_argument("--resume", type=Path, help="continue to the requested total PPO iteration")
source.add_argument("--evaluate", type=Path, help="measure each starting pose without updating weights")
parser.add_argument("--iterations", type=int, default=3000)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--inverted-fraction", type=float, default=0., help="fraction of all starts on the back")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
if min(args.iterations, args.num_envs) < 1 or not 0. <= args.inverted_fraction <= .5:
    parser.error("positive iterations/environments and an inverted fraction in [0, .5] required")
if args.evaluate and args.num_envs < 5:
    parser.error("evaluation needs at least 5 environments to cover all starting poses")
checkpoint_path = args.resume or args.evaluate or args.base
if not checkpoint_path.is_file():
    parser.error(f"missing checkpoint {checkpoint_path}")
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0").app

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from recovery_training.checkpoint import policy_format
from recovery_training.environment import RobotEnvCfg
from recovery_training.getup_env import GetupEnv
from recovery_training.getup_policy import FORMAT, HISTORY, WIDTHS, TO_ENV, GetupActor, load_controller
from go2w_supermimic.core.policy import FRAME_DIM


class GetupRunner(OnPolicyRunner):
    def save(self, path, infos=None):
        env = self.env.unwrapped
        controller = env.controller
        controller.correction.load_state_dict(self.alg.policy.actor.state_dict())
        completed = self.current_learning_iteration + 1
        ckpt = dict(format=FORMAT, actor=controller.state_dict(), actor_hidden=list(controller.base.hidden),
                    dt=env.step_dt, history=HISTORY, env_action_order=TO_ENV, actor_wheel_vel=False,
                    completed=completed, ppo=self.alg.policy.state_dict(), optimizer=self.alg.optimizer.state_dict())
        final = Path(path).parent / f"getup_{completed:05d}.pt"
        temporary = final.with_suffix(".tmp")
        torch.save(ckpt, temporary)
        temporary.replace(final)


@torch.inference_mode()
def evaluate(env):
    observations, _ = env.reset(seed=args.seed)
    groups = env.group.clone()
    ever = torch.zeros_like(env.did_get_up)
    first_time = torch.full_like(env.stable_ticks, -1)
    # Stop before DirectRLEnv resets the trial.
    for step in range(env.max_episode_length - 2):
        residual = env.controller.correction(observations["policy"])
        observations, _, terminated, timeout, _ = env.step(residual)
        if (terminated | timeout).any():
            raise RuntimeError("Trial reset before evaluation finished")
        first_time[(~ever) & env.did_get_up] = step + 1
        ever |= env.did_get_up
    report = {}
    for group, name in enumerate(("standing", "prone", "left", "right", "back")):
        mask = groups == group
        times = first_time[mask & ever].float() * env.step_dt
        if group:
            times -= env.settle_ticks * env.step_dt
        report[name] = dict(trials=int(mask.sum()), ever_stood=int(ever[mask].sum()),
                            stable_at_end=int((env.stable_ticks[mask] >= env.hold_ticks).sum()),
                            median_time_s=float(times.median()) if len(times) else None)
    return report


def main():
    torch.manual_seed(args.seed)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    controller = load_controller(ckpt)
    if args.resume and policy_format(ckpt) != FORMAT:
        parser.error("--resume needs a get-up PPO checkpoint")
    if not args.resume and not args.evaluate and policy_format(ckpt) == FORMAT:
        parser.error("use --resume with a get-up checkpoint")
    completed = ckpt["completed"] if args.resume else 0
    if args.resume and completed >= args.iterations:
        parser.error("--iterations must exceed the completed PPO updates")
    if not isinstance(controller, GetupActor):
        controller = GetupActor(controller)
    cfg = RobotEnvCfg()
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = args.num_envs, args.seed, 10.
    cfg.observation_space = FRAME_DIM * HISTORY
    cfg.state_space = cfg.observation_space + 38 + 7
    cfg.strong_push = cfg.turn_push = cfg.standing_recovery = True
    cfg.expanded_leg_actions = True
    cfg.push_ceiling_n = 1200.
    run = args.output or ROOT / "runs" / ("getup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory = {run}", flush=True)
    env = GetupEnv(cfg, controller, inverted_fraction=args.inverted_fraction, evaluation=bool(args.evaluate))
    try:
        if args.evaluate:
            result = evaluate(env)
            (run / "result.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
            return
        params = dict(policy=dict(class_name="ActorCritic", init_noise_std=.50, noise_std_type="log",
                                  actor_hidden_dims=list(WIDTHS), critic_hidden_dims=[256, 128],
                                  activation="elu"),
                      algorithm=dict(class_name="PPO", learning_rate=3e-4, num_learning_epochs=4,
                                     num_mini_batches=4, clip_param=.2, gamma=.99, lam=.95,
                                     entropy_coef=.002, schedule="fixed"),
                      num_steps_per_env=48, save_interval=100, empirical_normalization=False)
        (run / "run.json").write_text(json.dumps(dict(args=vars(args), ppo=params, checkpoint=checkpoint_path),
                                                 indent=2, default=str))
        runner = GetupRunner(RslRlVecEnvWrapper(env), params, log_dir=str(run), device=env.device)
        runner.alg.policy.actor.load_state_dict(controller.correction.state_dict())
        if args.resume:
            runner.alg.policy.load_state_dict(ckpt["ppo"])
            runner.alg.optimizer.load_state_dict(ckpt["optimizer"])
            runner.current_learning_iteration = completed
        runner.learn(num_learning_iterations=args.iterations - completed)
        expected = run / f"getup_{args.iterations:05d}.pt"
        if not expected.is_file():
            raise RuntimeError(f"Missing final checkpoint {expected}")
        print(f"Saved {expected}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
    app.close()
