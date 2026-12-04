"""Train or evaluate robot closed-loop recovery with a frozen standing actor."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "references/go2w-supermimic"))
WARM_START = ROOT / "runs/getup_8500_live_ppo_s44/reference_04500.pt"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", "--init-bc", dest="init", type=Path, help="warm-start a BC or PPO get-up actor")
    source.add_argument("--resume", type=Path, help="restore PPO and optimizer; iterations is the new total")
    source.add_argument("--evaluate", type=Path, help="evaluate one checkpoint or a directory")
    source.add_argument("--pack", type=Path, help="get-up checkpoint to bundle with --standing-checkpoint and write to --output")
    parser.add_argument("--standing-checkpoint", type=Path, help="override the bundled standing actor")
    parser.add_argument("--baseline", type=Path, help="also score this warm start during validation")
    parser.add_argument("--candidates", type=Path, nargs="+", default=[],
                        help="additional files or training directories for validation")
    parser.add_argument("--iterations", type=int, default=512)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps-per-env", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--noise", type=float, default=.15, help="initial noise std on warm start")
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--epochs", type=int, default=1, help="PPO passes per rollout")
    parser.add_argument("--minibatches", type=int, default=2)
    parser.add_argument("--target-kl", type=float, default=.015, help="actor KL budget per rollout")
    parser.add_argument("--save-interval", type=int, default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenario", choices=["suite","validation","drop","push","standing"],
                        help="evaluation scenario; training uses the mixed distribution")
    parser.add_argument("--force", type=float, default=950.)
    parser.add_argument("--duration", type=float, help="duration of the single initial push in seconds")
    args = parser.parse_args()
    if args.pack and not (args.standing_checkpoint and args.output):
        parser.error("--pack requires --standing-checkpoint and an --output .pt path")
    args.scenario = (args.scenario or "validation") if args.evaluate else "mixed"
    if args.duration is not None and (args.scenario != "push" or not math.isfinite(args.duration)
                                      or round(args.duration / .02) < 1):
        parser.error("--duration requires a push evaluation and at least one control step")
    if args.num_envs is None:
        args.num_envs = (32 if args.scenario == "standing" else 128) if args.evaluate else 1024
    if args.seed is None:
        args.seed = 308041 if args.evaluate else 63
    if min(args.iterations,args.steps_per_env,args.save_interval,args.num_envs,args.epochs,args.minibatches) < 1 or args.target_kl <= 0:
        parser.error("rollout sizes and update counts must be positive")
    return args


def read_checkpoint(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def report_json(path, data):
    path.with_suffix(".tmp").write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")
    path.with_suffix(".tmp").replace(path)


def run_directory(args):
    task = "getup_reference_eval" if args.evaluate else "getup_reference"
    directory = args.output or ROOT / "runs" / (task + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    directory.mkdir(exist_ok=False, parents=True)
    print(f"Run directory = {directory.resolve()}", flush=True)
    return directory


def make_config(args, episode_length_s=18.):
    from recovery_training.environment import RobotEnvCfg
    from recovery_training.getup_policy import HISTORY
    from go2w_supermimic.core.policy import FRAME_DIM

    cfg = RobotEnvCfg()
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = args.num_envs, args.seed, episode_length_s
    cfg.observation_space = FRAME_DIM * HISTORY
    cfg.state_space = cfg.observation_space + 38 + 3
    cfg.standing_recovery = cfg.expanded_leg_actions = True
    cfg.disturbances = False  # The get-up environment owns the force schedule.
    return cfg


def train(args):
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from recovery_training.getup_reference_policy import FORMAT, HIDDEN, load_reference_actors, standing_payload
    from recovery_training.getup_reference_env import ReferenceGetupEnv
    from recovery_training.getup_ppo_anchor import GetupPPO

    parent_path = args.resume or args.init or WARM_START
    parent = read_checkpoint(parent_path)
    actor, base = load_reference_actors(parent, args.standing_checkpoint)
    standing = standing_payload(parent, args.standing_checkpoint)
    completed = parent["completed"] if args.resume else 0
    if args.iterations <= completed:
        raise ValueError("total updates must exceed completed updates on resume")
    params = dict(policy=dict(class_name="ActorCritic", init_noise_std=args.noise, noise_std_type="log",
                              actor_hidden_dims=list(HIDDEN), critic_hidden_dims=[256, 128], activation="elu"),
                  algorithm=dict(class_name="PPO", learning_rate=args.lr, num_learning_epochs=args.epochs,
                                 num_mini_batches=args.minibatches, clip_param=.2, gamma=.995, lam=.985,
                                 entropy_coef=args.entropy, schedule="fixed"),
                  num_steps_per_env=args.steps_per_env, save_interval=1, empirical_normalization=False)
    training = dict(source=str(parent_path.resolve()), standing_override=args.standing_checkpoint and str(args.standing_checkpoint.resolve()), standing_step=standing["step"], distribution="half uniform drop, half standing push",
                    friction=[.6,1.], demo_weight=0., scheduler="cosine to 0.1 x initial LR",
                    target_kl=args.target_kl, reward="continuous safety cost plus first violation and safe recovery",
                    starting_update=completed, initial_action_std=(parent["ppo"]["log_std"].exp().tolist()
                                                                  if args.resume else args.noise),
                    ppo=deepcopy(params))
    run = run_directory(args)
    report_json(run / "run.json", dict(args=vars(args), training=training, standing_step=standing["step"]))

    class Runner(OnPolicyRunner):
        def save(self, path, infos=None):
            count = self.current_learning_iteration + 1
            if count % args.save_interval and count != args.iterations:
                return
            path = run / f"reference_{count:05d}.pt"
            if path.exists():  # rsl_rl requests the final save twice.
                return
            data = dict(format=FORMAT, completed=count, training=training, standing=standing,
                        ppo=self.alg.policy.state_dict(), optimizer=self.alg.optimizer.state_dict(),
                        env_steps=env.training_step)
            for name in ("wheel_hold", "leg_impedance"):
                if getattr(base, name) is not None:
                    data[name] = getattr(base, name)
            torch.save(data, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)

    env = ReferenceGetupEnv(make_config(args, 18.), base, randomize_friction=True)
    try:
        runner = Runner(RslRlVecEnvWrapper(env), params, log_dir=str(run), device=env.device)
        if args.resume:
            runner.alg.policy.load_state_dict(parent["ppo"])
            runner.alg.optimizer.load_state_dict(parent["optimizer"])
            runner.current_learning_iteration = completed
            env.training_step = int(parent.get("env_steps", 0))
        else:
            runner.alg.policy.actor.load_state_dict(actor.state_dict())
        runner.alg = GetupPPO(runner.alg, env, args.iterations, completed, args.target_kl)
        runner.learn(num_learning_iterations=args.iterations - completed)
        final = run / f"reference_{args.iterations:05d}.pt"
        if not final.is_file():
            raise RuntimeError(f"missing final checkpoint {final}")
        print(f"Saved {final}", flush=True)
    finally:
        env.close()


def evaluate_suite(args):
    import subprocess
    override = ["--standing-checkpoint", str(args.standing_checkpoint)] if args.standing_checkpoint else []
    root = run_directory(args)
    results = {}
    cases = [("standing",32,475.), ("drop",args.num_envs,0.)]
    cases.extend(("push",32,f) for f in (700.,950.,1200.))
    # Kit owns process-global state. Create a fresh simulation for each scene size.
    for scenario,n,force in cases:
        output = root / (f"push_{force:g}" if scenario == "push" else scenario)
        subprocess.run([sys.executable, __file__, "--evaluate", str(args.evaluate), "--scenario",scenario,
                        "--num-envs",str(n),"--seed",str(args.seed),"--force",str(force),
                        "--output",str(output), *override],check=True)
        results[output.name] = json.loads((output / "result.json").read_text())["checkpoints"]
    report_json(root / "result.json", dict(settings=vars(args), cases=results))


def evaluate(args):
    import torch
    from recovery_training.getup_reference_policy import load_reference_actors
    from recovery_training.getup_reference_env import ReferenceGetupEnv

    paths = [args.baseline] if args.baseline else []
    for candidate in [args.evaluate, *args.candidates]:
        paths.extend(sorted(candidate.glob("reference_*.pt")) if candidate.is_dir() else [candidate])
    paths = list(dict.fromkeys(p.resolve() for p in paths))
    if not paths:
        raise ValueError(f"No checkpoints at {args.evaluate}")
    run = run_directory(args)
    _, base = load_reference_actors(read_checkpoint(paths[0]), args.standing_checkpoint)
    env = ReferenceGetupEnv(make_config(args), base, scenario=args.scenario,
                            force_n=475. if args.scenario == "standing" else args.force,
                            randomize_friction=args.scenario in ("drop", "validation"))
    report = dict(settings=vars(args), checkpoints={}, selected=None)
    best = None
    try:
        with torch.inference_mode():
            for path in paths:
                actor, base = load_reference_actors(read_checkpoint(path), args.standing_checkpoint)
                env.base = base.to(env.device)
                env.fsm.set_standing_config(base.standing_config, env.bounds, base.wheel_hold, base.leg_impedance)
                actor.to(env.device)
                obs, _ = env.reset(seed=args.seed)
                if args.duration is not None:
                    env.duration.fill_(round(args.duration / env.step_dt))
                # Read the final interval before DirectRLEnv automatically resets on timeout.
                standing_checks = []
                check_ticks = {env.first_push + i * env.push_period for i in range(4)}
                for tick in range(1, env.max_episode_length - 1):
                    obs, _, done, timeout, _ = env.step(actor(obs["policy"]))
                    if (done | timeout).any():
                        raise RuntimeError("Unexpected reset during evaluation")
                    if args.scenario == "push" and tick == env.first_push:
                        pre_push_stable = (env.stable_ticks >= round(.5 / env.step_dt)).clone()
                    if args.scenario == "standing" and tick in check_ticks:
                        standing_checks.append((env.stable_ticks >= round(.5 / env.step_dt)).clone())
                fell, damping, getup, handoff, verified, stable, challenge = env.trial_stats.T
                controlled = getup | handoff
                safe = controlled & ~env.safety_flags.any(1)
                flags = dict(fell=fell,damping=damping,getup=getup,handoff=handoff,final_stable=stable,
                             fell_damping=fell & damping, fell_getup=fell & getup, fell_handoff_stable=fell & handoff & stable,
                             fell_control_safe=fell & safe, fell_self_righted_stable=fell & damping & ~getup & handoff & stable,
                             controlled=controlled, control_safe=safe,
                             safe_handoff_stable=safe & handoff & stable,
                             recovered_and_passed_challenge=challenge & stable)
                row = {k:int(v.sum()) for k,v in flags.items()}
                row.update(trials=env.num_envs, violations=dict(zip(env.SAFETY_NAMES, env.safety_flags.sum(0).tolist())))
                if args.scenario == "push":
                    row["heading_offset_deg"] = float(torch.rad2deg(env.heading[0]))
                    row["pre_stable"] = int(pre_push_stable.sum())
                    row["standing_throughout_and_stable"] = int((pre_push_stable & ~damping & ~fell & stable).sum())
                if args.scenario in ("push", "drop"):
                    row["challenges"] = int((env.challenge_tick >= 0).sum())
                if standing_checks:
                    checks = torch.stack(standing_checks)
                    row["pre_stable_then_each_push"] = checks.sum(1).tolist()
                    row["all_three_and_pre_stable"] = int(checks.all(0).sum())
                if args.scenario == "drop":
                    roll = torch.rad2deg(env.release_rpy[:,0]).abs()
                    groups = {"prone": roll < 30, "side": (roll >= 60) & (roll < 120), "back": roll >= 150,
                              "oblique": ((roll >= 30) & (roll < 60)) | ((roll >= 120) & (roll < 150))}
                    row["release_groups"] = {name:dict(trials=int(m.sum()),stable=int((stable & m).sum()),
                                                   safe_handoff_stable=int((safe & handoff & stable & m).sum()))
                                             for name,m in groups.items()}
                report["checkpoints"][str(path.resolve())] = row
                score = (row["safe_handoff_stable"],row["recovered_and_passed_challenge"],row["final_stable"])
                if args.scenario == "validation":
                    fractions = []
                    for name, mask in (("drop",env.drop),("push_fall",~env.drop & fell)):
                        attempts = int(mask.sum())
                        successes = int((safe & handoff & stable & mask).sum())
                        fractions.append(successes / max(1, attempts))
                        row[name] = dict(trials=attempts, safe_handoff_stable=successes,
                                         final_stable=int((stable & mask).sum()))
                    score = (min(fractions), sum(fractions), row["final_stable"])
                if args.scenario == "validation" and (best is None or score > best[0]):
                    best = (score,path)
                print(path.name,row,flush=True)
                report_json(run/"result.json",report)
        if best is not None:
            if args.standing_checkpoint:
                pack(best[1], args.standing_checkpoint, run / "best.pt")
            else:
                shutil.copyfile(best[1], run / "best.pt")
            report["selected"] = str(best[1].resolve())
        report_json(run/"result.json",report)
    finally:
        env.close()


def pack(getup_path, standing_path, output):
    import os
    from tempfile import NamedTemporaryFile
    import torch
    from recovery_training.getup_reference_policy import load_reference_actors, standing_payload
    data = read_checkpoint(getup_path)
    data["standing"] = standing_payload(data, standing_path)
    data.pop("wheel_hold", None)
    data.pop("leg_impedance", None)
    load_reference_actors(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent) as tmp:
        torch.save(data, tmp)
        tmp.flush()
        os.link(tmp.name, output)  # Publish atomically and preserve any existing checkpoint.
    print(f"Saved {output} (standing step {data['standing']['step']})", flush=True)


if __name__ == "__main__":
    args = arguments()
    if args.pack:
        pack(args.pack, args.standing_checkpoint, args.output)
        sys.exit(0)
    if args.evaluate and args.scenario == "suite":
        evaluate_suite(args)
        sys.exit(0)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        if args.evaluate:
            evaluate(args)
        else:
            train(args)
    finally:
        app.close()
