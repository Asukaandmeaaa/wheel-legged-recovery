"""Train a robot policy or evaluate deterministic standing recovery under scheduled pushes."""
import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=["baseline", "push", "residual"], default="push")
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--nominal", type=Path, help="baseline actor.pt for residual training")
parser.add_argument("--evaluate", type=Path, help="evaluate an exported actor.pt")
parser.add_argument("--force", type=float, default=120, help="scheduled horizontal evaluation force in N")
parser.add_argument("--viewer", action="store_true")
args = parser.parse_args()
if min(args.num_envs, args.iterations) < 1 or args.force < 0:
    parser.error("num-envs and iterations must be positive and force must be nonnegative")
if args.mode == "residual" and not (args.nominal or args.evaluate):
    parser.error("residual training requires --nominal")
app = AppLauncher(headless=not args.viewer, device="cuda:0").app

import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from recovery_training.environment import RobotEnv, RobotEnvCfg
from recovery_training.policy import ResidualActor


def evaluate(env, actor):
    """Each environment contributes exactly one trial, including early falls."""
    obs, _ = env.reset()
    alive = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    settled = torch.zeros_like(alive, dtype=torch.long)
    at_release = None
    with torch.inference_mode():
        for step in range(210):  # push at 2.0 s for 0.2 s, then observe recovery for 2 s
            obs, _, fallen, timed_out, _ = env.step(actor(obs["policy"]))
            alive &= ~(fallen | timed_out)
            data = env.robot.data
            if step == 109:
                # 100 settling steps + 10 loaded steps, using velocity before the next reset.
                speed = data.root_lin_vel_w[:, :2].norm(dim=1)
                at_release = float(speed[alive].mean()) if alive.any() else None
            stable = ((data.projected_gravity_b[:, 2] < -0.966)
                      & (data.root_lin_vel_b[:, :2].norm(dim=1) < 0.2)
                      & (data.root_ang_vel_b.norm(dim=1) < 0.5))
            settled = torch.where(alive & stable, settled + 1, 0)
    recovered = int((alive & (settled >= 25)).sum())
    return {"trials": env.num_envs, "recovered": recovered, "survived": int(alive.sum()),
            "success_rate": recovered / env.num_envs, "push_N": args.force, "duration_s": 0.2,
            "speed_at_release_m_s_survivor_mean": at_release,
            "directions": ["+x", "+y", "-x", "-y"], "criteria": "survive to 4.2 s and stable for final 0.5 s"}


def main():
    cfg = RobotEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.disturbances = args.mode != "baseline" or args.evaluate is not None
    cfg.history_frames = 4 if args.mode == "residual" else 1
    if args.evaluate:
        info = json.loads(args.evaluate.with_name("run.json").read_text())
        args.mode = info["mode"]
        cfg.history_frames = info["history_frames"]
        cfg.scheduled_force = args.force
        cfg.first_push_s = (2.0, 2.0)
    cfg.observation_space = 52 * cfg.history_frames
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = root / "runs" / (("eval" if args.evaluate else args.mode) + "_" + run_name)
    run.mkdir(parents=True)
    print(f"robot run directory = {run}", flush=True)
    env = RobotEnv(cfg)
    try:
        params = dict(policy=dict(class_name="ActorCritic", init_noise_std=0.45, actor_hidden_dims=[128, 128],
                                  critic_hidden_dims=[128, 128], activation="elu"),
                      algorithm=dict(class_name="PPO", learning_rate=3e-4, num_learning_epochs=5,
                                     num_mini_batches=4, clip_param=0.2, gamma=0.99, lam=0.95,
                                     entropy_coef=0.005, desired_kl=0.01, schedule="adaptive"),
                      num_steps_per_env=24, save_interval=50, empirical_normalization=False)
        meta = {**vars(args), "history_frames": cfg.history_frames, "ppo": copy.deepcopy(params),
                "simulation_dt": cfg.sim.dt, "decimation": cfg.decimation, "joint_names": env.robot.find_joints(
                    ".*", preserve_order=True)[1], "action_order": [env.robot.joint_names[i] for i in env.ids]}
        (run / "run.json").write_text(json.dumps(meta, default=str, indent=2))
        if args.evaluate:
            result = evaluate(env, torch.jit.load(str(args.evaluate), map_location=env.device).eval())
        else:
            wrapper = RslRlVecEnvWrapper(env)
            runner = OnPolicyRunner(wrapper, params, log_dir=str(run), device=env.device)
            if args.mode == "residual":
                base = torch.jit.load(str(args.nominal), map_location=env.device).eval()
                base(torch.zeros(1, 52, device=env.device))  # validate the nominal input before training
                runner.alg.policy.actor = ResidualActor(base).to(env.device)
                runner.alg.optimizer = torch.optim.Adam((p for p in runner.alg.policy.parameters() if p.requires_grad),
                                                        lr=runner.alg.learning_rate)
            runner.learn(num_learning_iterations=args.iterations)
            policy = runner.alg.policy.actor.eval()
            if not all(torch.isfinite(p).all() for p in policy.parameters()):
                raise RuntimeError("Policy contains nonfinite parameters")
            example = torch.zeros(1, cfg.observation_space, device=env.device)
            torch.jit.trace(policy, example).save(str(run / "actor.pt"))
            result = {"iterations": args.iterations, "transitions": args.iterations * args.num_envs * 24,
                      "push_events": env.n_pushes, "loaded_env_steps": env.n_loaded_steps}
        (run / "result.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    # Kit fast shutdown can terminate Python before an outstanding exception is printed.
    main()
    app.close()
