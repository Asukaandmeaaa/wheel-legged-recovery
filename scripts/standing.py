"""Train or evaluate robot standing recovery with the Go2W SuperMimic learner."""
import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "references/go2w-supermimic")]
from recovery_training.checkpoint import policy_format
from recovery_training.standing_config import StandingConfig, clip_standing_action

parser = argparse.ArgumentParser(description=__doc__)
for name, default in (("iterations", None), ("num-envs", 256), ("num-steps-per-env", 4),
                      ("buffer-len", 512), ("wm-batch", 128), ("wm-window", None), ("wm-updates", 2),
                      ("imag-batch", 128), ("horizon", None), ("warmup", None), ("seed", 42),
                      ("save-interval", 1000), ("log-interval", 50), ("curriculum-steps", None),
                      ("actor-schedule-start", None), ("actor-hold-iterations", None), ("gain-ramp-updates", 4000)):
    parser.add_argument("--" + name, type=int, default=default)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--actor-lr-scale", type=float)
parser.add_argument("--strong-push", action=argparse.BooleanOptionalAction,
                    help="50k standing-recovery protocol, horizontal impulses uniform from 200 to 1200 N")
parser.add_argument("--posture-reward", action=argparse.BooleanOptionalAction,
                    help="reward nominal joint angles and mirrored leg posture when settled (with --strong-push)")
parser.add_argument("--push-ceiling", type=float)
parser.add_argument("--push-duration-s", type=float, help="use this duration for every training pulse")
parser.add_argument("--impedance-from", help="take standing control parameters from a matching recovery bundle on resume")
parser.add_argument("--wheel-stance", action=argparse.BooleanOptionalAction,
                    help="strong-push posture training with loaded-stance wheel position, track and camber rewards")
parser.add_argument("--turn-push", action=argparse.BooleanOptionalAction,
                    help="wheel-stance fine-tuning on repeated quarter turns and short pulses")
parser.add_argument("--high-impulse", action=argparse.BooleanOptionalAction, help="high-impulse action scales, survival, curriculum and recovery reward")
parser.add_argument("--lateral-catch", action=argparse.BooleanOptionalAction, default=False,
                    help="reward bilateral support during side impacts and rehearse 0.10 s full-force pulses")
parser.add_argument("--lateral-replay", action=argparse.BooleanOptionalAction, default=False,
                    help="prefer a strong side-push window for half of each training batch")
parser.add_argument("--planted-stance", action=argparse.BooleanOptionalAction, default=False,
                    help="train for low wheel drift, low spin, and quiet unloaded legs across impulse durations")
parser.add_argument("--leg-action-scale-rad", type=float, nargs="+", metavar="RAD",
                    help="hip thigh calf amplitudes, or one shared amplitude")
for option in ("wheel-action-scale-rad-s", "max-tilt-deg", "min-height-m", "leg-soft-margin-deg",
               "leg-kp", "leg-kd", "wheel-kd"):
    parser.add_argument("--" + option, type=float)
parser.add_argument("--randomize-friction", action=argparse.BooleanOptionalAction, default=False, help="sample effective ground friction from 0.6 to 1.0 per robot")
parser.add_argument("--directions", type=int, help="uniform initial evaluation headings (16 for high impulse, 4 for legacy)")
parser.add_argument("--force", type=float, default=120, help="evaluation force in N")
group = parser.add_mutually_exclusive_group()
group.add_argument("--init-actor", help="initialize only the standing actor and convert its physical units")
group.add_argument("--resume", help="robot training checkpoint; iterations is the new total")
group.add_argument("--evaluate", help="robot checkpoint or 'nominal' for zero joint offsets and wheel targets")
parser.add_argument("--output", help="new run directory; defaults to a timestamped directory in runs/")
parser.add_argument("--viewer", action="store_true")
parser.add_argument("--single-load", action="store_true", help=argparse.SUPPRESS)
args = parser.parse_args()
checkpoint = None
if args.resume or (args.evaluate and args.evaluate != "nominal"):
    import torch
    checkpoint = torch.load(args.resume or args.evaluate, map_location="cpu", weights_only=True)
saved_config = checkpoint.get("config", {}) if checkpoint else {}
if checkpoint:
    physical = set(asdict(StandingConfig()))
    # Re-parse with saved defaults so explicit CLI values win, including --name=value.
    saved_names = physical | (set(vars(args)) if args.resume else set())
    runtime = {"init_actor", "evaluate", "resume", "output", "viewer", "single_load", "impedance_from"}
    parser.set_defaults(**{k: v for k, v in saved_config.items() if k in saved_names - runtime})
    args = parser.parse_args()
profile = saved_config
if args.impedance_from:
    if not args.resume:
        parser.error("--impedance-from requires --resume with the matching standing training checkpoint")
    bundle = torch.load(args.impedance_from, map_location="cpu", weights_only=True)
    standing = bundle.get("standing", {})
    weights = standing.get("actor", {})
    if (not weights or standing.get("step") != checkpoint["step"] or weights.keys() != checkpoint["actor"].keys()
            or any(not torch.equal(value, checkpoint["actor"][k]) for k, value in weights.items())):
        parser.error("the recovery bundle and resumed checkpoint must have the same standing actor and iteration")
    profile = dict(standing["config"])
    for key in ("leg_impedance", "wheel_hold"):
        profile[key] = bundle.get(key, profile.get(key))
    if not (profile["leg_impedance"] or profile["wheel_hold"]):
        parser.error("the supplied bundle has no standing impedance parameters")
    parser.set_defaults(**{k:v for k,v in profile.items() if k in asdict(StandingConfig())})
    args = parser.parse_args()
args.leg_impedance = profile.get("leg_impedance")
args.wheel_hold = profile.get("wheel_hold")
settings = StandingConfig.from_config({k: v for k, v in vars(args).items() if v is not None})
for name, value in asdict(settings).items():
    setattr(args, name, value)
if args.directions is None:
    args.directions = 16 if settings.high_impulse else 4
if args.directions < 1:
    parser.error("--directions must be positive")
if args.turn_push is None:
    args.turn_push = args.high_impulse
if args.wheel_stance is None:
    args.wheel_stance = args.turn_push
if args.posture_reward is None:
    args.posture_reward = args.wheel_stance
if args.strong_push is None:
    args.strong_push = args.posture_reward or args.wheel_stance or args.turn_push
if args.lateral_catch and not (args.high_impulse and args.turn_push and args.strong_push):
    parser.error("--lateral-catch requires high-impulse turn-push training")
if args.planted_stance and not (args.high_impulse and args.turn_push and args.strong_push):
    parser.error("--planted-stance requires high-impulse turn-push training")
if args.push_duration_s is not None:
    if not args.strong_push or not math.isfinite(args.push_duration_s) or args.push_duration_s <= 0:
        parser.error("--push-duration-s requires strong-push training and a positive finite duration")
    ticks = args.push_duration_s / .02
    if round(ticks) < 1 or not math.isclose(ticks, round(ticks), abs_tol=1e-8):
        parser.error("--push-duration-s must cover a whole number of 20 ms control ticks")
if (args.wheel_hold or args.leg_impedance) and not args.evaluate and not (args.high_impulse and args.strong_push):
    parser.error("training with standing impedance needs the high-impulse wheel-load model")
if args.warmup is None:
    args.warmup = 1500 if args.high_impulse else 300
if args.curriculum_steps is None:
    args.curriculum_steps = 48000 if args.high_impulse else 24000
if args.actor_lr_scale is None:
    args.actor_lr_scale = .05 if args.high_impulse else .1
for name, legacy, strong in (("iterations", 30000, 30000 if args.high_impulse else 50000), ("wm_window", 8, 16), ("horizon", 8, 24),
                             ("push_ceiling", 120., 800. if args.high_impulse else 1200.)):
    if getattr(args, name) is None:
        setattr(args, name, strong if args.strong_push else legacy)
if min(args.num_envs, args.iterations, args.num_steps_per_env, args.wm_window, args.wm_batch,
       args.wm_updates, args.imag_batch, args.horizon, args.save_interval, args.log_interval,
       args.curriculum_steps, args.gain_ramp_updates, args.lr, args.actor_lr_scale) <= 0 or args.warmup < 0:
    parser.error("training sizes and lr must be positive; warmup must be nonnegative")
if args.buffer_len < max(args.horizon + 1, args.wm_window):
    parser.error("replay length must cover the imagination horizon plus one and the world model window")
if args.resume and args.iterations <= checkpoint["step"]:
    parser.error("--iterations must exceed the iteration stored in the resumed checkpoint")


def run_directory():
    if args.output:
        run = Path(args.output).resolve()
    else:
        prefix = "standing_eval_" if args.evaluate else "standing_"
        run = ROOT / "runs" / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=True)
    print(f"robot run directory = {run}", flush=True)
    return run


# Separate processes give matched trials the same scene, solver initialization,
# world coordinates and random draws. Kit is launched only in the workers.
if args.evaluate and not args.single_load:
    output = run_directory()
    results = []
    for force in dict.fromkeys([0., args.force]):
        scenario = output / ("quiet" if force == 0 else "push")
        cmd = [sys.executable, __file__, "--single-load", "--evaluate", args.evaluate,
               "--num-envs", str(args.num_envs), "--seed", str(args.seed),
               "--force", str(force), "--directions", str(args.directions), "--output", str(scenario)]
        cmd.append("--high-impulse" if settings.high_impulse else "--no-high-impulse")
        for name, value in asdict(settings).items():
            if name != "high_impulse":
                values = value if isinstance(value, tuple) else (value,)
                cmd.extend(["--" + name.replace("_", "-"), *map(str, values)])
        if args.viewer:
            cmd.append("--viewer")
        subprocess.run(cmd, check=True)
        results.append(json.loads((scenario / "result.json").read_text()))
    report = dict(checkpoint=args.evaluate, seed=args.seed, standing_config=asdict(settings), results=results)
    (output / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    sys.exit(0)

from isaaclab.app import AppLauncher
if args.viewer:
    print("Isaac Lab 正在启动。首次编译 RTX 着色器时视口可能黑屏数分钟，"
          "终端显示 Completed setting up the environment 后即可观看 robot。", flush=True)
app = AppLauncher(headless=not args.viewer, device="cuda:0").app

import torch
from go2w_supermimic.core.policy import FRAME_DIM, critic_input
from go2w_supermimic.core.train import actor_learning_rate
from recovery_training.standing_world_model import StandingLearner, StandingReplay
from recovery_training.environment import RobotEnvCfg, RobotEnv
from recovery_training.standing_actor import initialize_actor
from recovery_training.getup_policy import load_controller
from recovery_training.supermimic import FORMAT, RobotBridge, imagined_step
from recovery_training.standing_task import TARGET_TRACK_M, stance_geometry, standing_pose_errors


def train(env, run):
    # Upstream learner options; the robot entry exposes only flat-standing controls.
    args.device = env.device
    args.wm_hidden = [512, 512, 512]
    args.actor_hidden = args.critic_hidden = [256, 128, 64]
    args.history = 5
    args.compile_imagination = False
    args.gamma, args.lam = 0.99, 0.95
    args.critic_epochs, args.critic_minibatches = 2, 2
    args.actor_grad_clip_element = 0.1
    args.actor_ramp_iterations = 500 if args.posture_reward else 1000
    if args.actor_hold_iterations is None:
        args.actor_hold_iterations = 1000 if args.posture_reward else 5000
    if args.actor_schedule_start is None:
        args.actor_schedule_start = args.warmup if args.high_impulse else 0
    args.lr_decay_iterations = max(1, args.iterations - args.actor_schedule_start - args.actor_hold_iterations)
    args.lr_final_frac = .03
    bridge = RobotBridge(env, args.history)
    learner = StandingLearner(args)
    args.standing_brace = profile.get("standing_brace")
    learner.format = FORMAT
    learner.imagined_step = imagined_step(learner, bridge.to_env, env.step_dt, env.cfg, env.standing_config,
                                         env.leg_action_bounds, getattr(bridge, "leg_bounds", None))
    if args.resume:
        if "output_gain" in checkpoint["actor"]:
            learner.actor.output_gain = checkpoint["actor"]["output_gain"].to(env.device)
        args.initial_output_gain = saved_config.get("initial_output_gain")
    if args.init_actor:
        source = torch.load(args.init_actor, map_location="cpu", weights_only=True)
        if policy_format(source) != FORMAT:
            raise ValueError("--init-actor requires a robot standing checkpoint")
        original = load_controller(source)
        args.standing_brace = source.get("config", {}).get("standing_brace")
        args.initial_output_gain = initialize_actor(learner.actor, original, original.standing_config,
                                                    env.standing_config, bridge.to_env)
    learner.actor.configure_brace(args.standing_brace, env.standing_config)
    initial_gain = getattr(args, "initial_output_gain", None)
    if initial_gain is not None:
        initial_gain = learner.actor.output_gain.new_tensor(initial_gain)
    start = learner.load(args.resume, bridge.to_env, env.step_dt) if args.resume else 0
    for optimizer in learner.optimizers:
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    env.training_step = learner.env_steps
    replay = StandingReplay(args.buffer_len, env.num_envs, env.device, FRAME_DIM * args.history,
                            lateral_replay=args.lateral_replay)
    seed_keys = ("state", "previous", "history", "context", "valid", "command", "bias")
    if bridge.impedance:
        for key in ("wheel_offset", "control_loads"):
            replay.data[key] = torch.zeros_like(replay.data["wheel_loads_n"])
        seed_keys += ("wheel_offset", "control_loads")
    noise = torch.zeros_like(bridge.previous)
    noise_std = .15
    falls = 0
    load_errors = torch.zeros(4, device=env.device)
    prediction_errors = torch.zeros(2, 2, device=env.device)  # quiet / loaded, squared error / count
    begin = time.monotonic()
    metadata = dict(vars(args), task_format=FORMAT, step_dt_s=env.step_dt,
                    actor_action_joints=[env.robot.joint_names[env.ids[i]] for i in env.canonical_slots])
    if args.strong_push and not args.high_impulse:
        metadata.update(push_min_n=200., force_curriculum=False,
                        push_distribution="uniform_horizontal_azimuth_and_uniform_magnitude",
                        impulse_duration_s=[0.16, 0.24], short_gap_probability=0.2,
                        short_gap_s=[0.4, 1.0], normal_gap_s=[2., 5.], reward="strong_recovery_v1")
        if args.posture_reward:
            metadata["reward"] = "strong_recovery_posture_v2"
        if args.wheel_stance:
            metadata["reward"] = "strong_recovery_wheel_stance_v3"
        if args.turn_push:
            metadata.update(push_distribution="per_episode_mixture", impulse_duration_s=[.1, .24],
                            episode_groups=[
                                dict(probability=.6, force_n=[425, 500], duration_s=.2, gap_s=2., turn_deg=[-90, 90]),
                                dict(probability=.2, force_n=[800, 1000], duration_s=.1),
                                dict(probability=.2, force_n=[200, args.push_ceiling], duration_s=[.16, .24])])
    if args.high_impulse:
        channel_std = [.08] * 12 + [.07] * 4
        noise_std = noise.new_tensor(channel_std)
        metadata.update(push_min_n=0, push_distribution="per_episode_mixture",
                        force_curriculum=True, curriculum_unit="control_steps",
                        initial_strong_force_n=[min(400., args.push_ceiling), min(500., args.push_ceiling)],
                        reward="high_impulse_wheel_loads", exploration_noise_std=channel_std,
                        impulse_duration_s=[.16, .20], episode_groups=[
                            dict(probability=.55, force_n=args.push_ceiling, duration_s=.2, gap_s=2.,
                                 turn_deg=[-90, 90], initial_cardinal_probability=.2),
                            dict(probability=.25, force_n=[.5 * args.push_ceiling, args.push_ceiling], duration_s=[.16, .20]),
                            dict(probability=.20, force_n=[0, min(300., args.push_ceiling)], zero_probability=.5)])
        if args.lateral_catch:
            metadata.update(reward="lateral_catch_wheel_loads")
            if args.push_duration_s is None:
                metadata.update(impulse_duration_s=[.10, .20])
                metadata["episode_groups"][1].update(short_pulse_probability=.75,
                                                     short_force_at_full_curriculum_n=args.push_ceiling,
                                                     short_duration_s=.10)
        if args.planted_stance:
            metadata.update(reward="planted_stance")
            if args.push_duration_s is None:
                metadata.update(impulse_duration_s=[.08, .20])
                metadata["episode_groups"][0].update(varied_duration_probability=.65, varied_duration_s=[.08, .18])
    if args.push_duration_s is not None:
        metadata["impulse_duration_s"] = [args.push_duration_s, args.push_duration_s]
        if args.planted_stance:
            metadata["reward"] = "planted_stance_worst_wheel"
        for group in metadata.get("episode_groups", []):
            group["duration_s"] = args.push_duration_s
    if args.randomize_friction:
        metadata["friction_range"] = [.6, 1.]
    (run / "run.json").write_text(json.dumps(metadata, indent=2))
    with (run / "metrics.jsonl").open("a" if args.resume else "w") as log:
        for it in range(start, args.iterations):
            # High-impulse warmup counts from the original run, including after resume.
            update_actor = (it if args.high_impulse else it - start) >= args.warmup
            actor_lr = 0. if args.high_impulse and not update_actor else actor_learning_rate(args, it)
            learner.optimizers[1].param_groups[0]["lr"] = actor_lr
            with torch.no_grad():
                for substep in range(args.num_steps_per_env):
                    state, history, previous = bridge.state(), bridge.history, bridge.previous
                    if not args.high_impulse or update_actor:
                        learner.actor.norm.update(history)
                    noise = 0.95 * noise + (1 - 0.95**2)**0.5 * torch.randn_like(noise)
                    action = (learner.actor(history) + noise_std * noise).clamp(-1, 1)
                    action = clip_standing_action(action, env.leg_action_bounds)
                    control = {}
                    if bridge.impedance:
                        control = dict(wheel_offset=bridge.wheel_offset, control_loads=env.peak_wheel_loads())
                        action = bridge.applied_action(action, state, control["control_loads"])
                    nxt, delta, ctx, valid, fallen = bridge.step(action)
                    if not torch.isfinite(nxt).all():
                        raise RuntimeError("Nonfinite robot simulation state")
                    learner.critic.norm.update(critic_input(state, bridge.command, ctx, previous))
                    learner.target.norm.load_state_dict(learner.critic.norm.state_dict())
                    measured_loads = env.normal_loads
                    replay.add(state=state, action=action, previous=previous, context=ctx, next=nxt,
                               pose=delta, valid=valid[:, None], wheel_loads_n=measured_loads,
                               history=history, command=bridge.command, bias=bridge.bias, **control)
                    if substep == args.num_steps_per_env - 1:
                        prediction, _ = learner.model(state, action, previous, ctx)
                        load_prediction = learner.model.wheel_loads(prediction, action)
                        load_errors += (load_prediction[valid] - measured_loads[valid]).abs().sum(0)
                        squared = (prediction[:, 4:6] - nxt[:, 4:6]).square().sum(1)
                        loaded = ctx[:, -1] > 0
                        for group, mask in enumerate((valid & ~loaded, valid & loaded)):
                            prediction_errors[group, 0] += squared[mask].sum()
                            prediction_errors[group, 1] += mask.sum()
                    if valid.any():
                        learner.model.update_stats(state[valid], action[valid], previous[valid],
                                                   ctx[valid], nxt[valid], delta[valid])
                    noise[~valid] = 0
                    falls += int(fallen.sum())
                    learner.env_steps += 1
            wm = actor = critic = None
            if replay.size >= args.wm_window:
                for _ in range(args.wm_updates):
                    wm = learner.fit(replay.sample_world_model(args.wm_batch, args.wm_window))
            if (args.high_impulse or update_actor) and replay.size >= args.horizon + 1 and wm is not None:
                seq = replay.sample(args.imag_batch, args.horizon + 1, keys=seed_keys)
                seed = {k: v[:, 0] for k, v in seq.items()}
                if bridge.impedance:
                    seed["world_pose"] = (seed["wheel_offset"], seed["control_loads"])
                # Use measured perturbations as exogenous inputs. After a reset,
                # a new episode's force schedule must never enter this rollout.
                valid_prefix = seq["valid"][:, :-1].cumprod(1)
                contexts = torch.cat((seq["context"][:, :1], seq["context"][:, 1:] * valid_prefix), dim=1)
                seed["context_sequence"] = contexts
                actor, critic = learner.improve(seed, {}, {}, bridge.to_env, env.step_dt, update_actor=update_actor)
                if update_actor and initial_gain is not None:
                    fraction = min(1., learner.policy_updates / args.gain_ramp_updates)
                    learner.actor.output_gain.copy_(torch.lerp(initial_gain, torch.ones_like(initial_gain), fraction))
            if (it + 1) % args.log_interval == 0 or it + 1 == args.iterations:
                row = dict(iteration=it + 1, transitions_this_run=(it + 1 - start) * args.num_steps_per_env * env.num_envs,
                           wm_loss=wm, load_loss=learner.load_loss, actor_loss=actor, critic_loss=critic,
                           policy_updates=learner.policy_updates, skipped_updates=learner.skipped_updates,
                           falls_since_log=falls, pushes_this_run=env.n_pushes, elapsed_s=time.monotonic()-begin,
                           torch_peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                count = int(prediction_errors[:, 1].sum())
                row["wheel_load_mae_n"] = (load_errors / count).tolist() if count else None
                load_errors.zero_()
                for name, (error, count) in zip(("quiet", "loaded"), prediction_errors.tolist()):
                    row[f"next_vxy_rmse_{name}_m_s"] = (error / count) ** 0.5 if count else None
                if args.strong_push:
                    counts = env.push_quadrants.tolist()
                    row.update(push_quadrants_since_log=counts,
                               push_duration_ticks_since_log=[int(env.duration_min), int(env.duration_max)] if sum(counts) else None,
                               push_min_n_since_log=float(env.push_min) if sum(counts) else None,
                               push_max_n_since_log=float(env.push_max) if sum(counts) else None)
                    env.push_quadrants.zero_()
                    env.push_min.fill_(float("inf"))
                    env.push_max.zero_()
                    env.duration_min.fill_(torch.iinfo(torch.long).max)
                    env.duration_max.zero_()
                    if args.push_duration_s is not None:
                        row.update(nonzero_pushes_started=int(env.pulses_started),
                                   nonzero_pushes_completed=int(env.pulses_completed),
                                   nonzero_pushes_interrupted_by_reset=int(env.pulses_interrupted))
                if args.turn_push:
                    row["pushes_focus_random_light_since_log" if args.high_impulse else "pushes_focus_short_broad_since_log"] = env.group_pushes.tolist()
                    row["focus_quarter_turns_since_log"] = int(env.quarter_turns)
                    env.group_pushes.zero_()
                    env.quarter_turns.zero_()
                if args.posture_reward:
                    row["actor_lr"] = learner.optimizers[1].param_groups[0]["lr"]
                prediction_errors.zero_()
                line = json.dumps(row, allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)
                falls = 0
            if (it + 1) % args.save_interval == 0 or it + 1 == args.iterations:
                learner.save(run / f"model_{it + 1}.pt", it + 1, bridge.to_env, env.step_dt)


def settled_pose_metrics(state, settled, tracks, camber_sin):
    if not settled.any():
        return dict(pose_rms_deg=None, symmetry_rms_deg=None, front_track_m=None,
                    rear_track_m=None, worst_wheel_camber_deg=None)
    pose, symmetry = standing_pose_errors(state[settled])
    front_track, rear_track = tracks[settled].mean(0).tolist()
    worst_camber = camber_sin[settled].amax(1).clamp_max(1).asin().rad2deg().mean()
    return dict(pose_rms_deg=math.degrees(float(pose.sqrt().mean())),
                symmetry_rms_deg=math.degrees(float(symmetry.sqrt().mean())),
                front_track_m=front_track, rear_track_m=rear_track, worst_wheel_camber_deg=float(worst_camber))


@torch.inference_mode()
def evaluate(env, force):
    # Same initial states for both loads and every checkpoint.
    env.cfg.scheduled_force = force
    env.reset(seed=args.seed)
    bridge = RobotBridge(env, 5)
    actor = None
    if args.evaluate != "nominal":
        ckpt = checkpoint
        from recovery_training.getup_policy import FORMAT as GETUP_FORMAT, load_controller
        actor = load_controller(ckpt).to(env.device)
        env.cfg.expanded_leg_actions = bridge.impedance or policy_format(ckpt) == GETUP_FORMAT
    start_xy = bridge.pose()[:, :2]
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    settled = torch.zeros_like(alive, dtype=torch.long)
    all_stable = alive.clone()
    geometry_ticks = torch.zeros_like(settled)
    all_geometry = alive.clone()
    per_push = []
    settled_motion = torch.zeros_like(settled)
    pass_motion = alive.clone()
    dt = env.step_dt
    first = round(env.cfg.first_push_s[0] / dt)
    period = round(env.cfg.scheduled_period_s / dt)
    loaded = round(0.2 / dt)
    hold = round(0.5 / dt)
    for tick in range(first + 3 * period):
        action = actor(bridge.history) if actor is not None else torch.zeros_like(bridge.previous)
        action = clip_standing_action(action, env.leg_action_bounds)
        if bridge.impedance:
            action = bridge.applied_action(action, bridge.state(), env.peak_wheel_loads())
        state, _, _, valid, _ = bridge.step(action)
        alive &= valid
        d = env.robot.data
        tilt = d.projected_gravity_b[:, 2] < -0.965925826
        still = (d.root_link_lin_vel_w[:, :2].norm(dim=-1) < 0.2) & (d.root_link_ang_vel_b.norm(dim=-1) < 0.5)
        normal_loads = env.normal_loads
        supported = settings.settled_wheels(normal_loads).all(1)
        settled_motion = torch.where(alive & tilt & still, settled_motion + 1, 0)
        stable = alive & tilt & still & supported
        settled = torch.where(stable, settled + 1, 0)
        _, center_error_sq, camber_sin, tracks = stance_geometry(state)
        geometry_ok = ((center_error_sq <= .05**2).all(1)
                       & (camber_sin <= math.sin(math.radians(8))).all(1)
                       & ((tracks - TARGET_TRACK_M).abs() <= .05).all(1))
        geometry_ticks = torch.where(stable & geometry_ok, geometry_ticks + 1, 0)
        if tick == first - 1:
            pre = settled >= hold
            all_stable &= pre
            pass_motion &= settled_motion >= hold
            pre_loads = normal_loads.clone()
            pre_pose = settled_pose_metrics(state, pre, tracks, camber_sin)
            pre_geometry = geometry_ticks >= hold
            all_geometry &= pre_geometry
        if tick < first:
            continue
        phase = (tick - first) % period
        if phase == loaded - 1:
            settled.zero_()
            settled_motion.zero_()
            geometry_ticks.zero_()
            release_speed = d.root_link_lin_vel_w[:, :2].norm(dim=-1)
            alive_at_release = alive.clone()
            recovery = torch.full_like(settled, -1)
        if phase >= loaded:
            reached = (recovery < 0) & (settled >= hold)
            recovery[reached] = phase - loaded + 1
        if phase == period - 1:
            recovered = settled >= hold
            recovered_geometry = geometry_ticks >= hold
            all_geometry &= recovered_geometry
            all_stable &= recovered
            pass_motion &= settled_motion >= hold
            times = recovery[recovery >= 0].float() * dt
            speeds = release_speed[alive_at_release]
            per_push.append(dict(survived=int(alive.sum()), stable_at_end=int(recovered.sum()),
                                 wheel_stance_at_end=int(recovered_geometry.sum()),
                                 **settled_pose_metrics(state, recovered, tracks, camber_sin),
                                 ever_recovered=len(times), motion_stable_at_end=int((settled_motion >= hold).sum()),
                                 mean_release_speed_m_s=float(speeds.mean()) if len(speeds) else None,
                                 median_confirmed_recovery_s=float(times.median()) if len(times) else None))
    drift = (bridge.pose()[:, :2] - start_xy).norm(dim=-1)[alive]
    headings = torch.arange(env.num_envs, device=env.device) % args.directions
    by_heading = []
    for heading in headings.unique().tolist():
        mask = headings == heading
        by_heading.append(dict(initial_deg=360 * heading / args.directions, trials=int(mask.sum()),
                               survived=int(alive[mask].sum()), stable=int(all_stable[mask].sum()),
                               wheel_stance=int(all_geometry[mask].sum())))
    return dict(force_n=force, by_heading=by_heading, trials=env.num_envs, quiet_before_first=int(pre.sum()), survived=int(alive.sum()),
                all_three_and_pre_stable=int(all_stable.sum()), all_three_and_pre_motion_stable=int(pass_motion.sum()),
                pre_mean_wheel_loads_n=pre_loads.mean(0).tolist(), per_push=per_push,
                pre_settled_pose=pre_pose,
                pre_wheel_stance=int(pre_geometry.sum()), all_three_and_pre_wheel_stance=int(all_geometry.sum()),
                survivor_mean_final_drift_m=float(drift.mean()) if len(drift) else None)


def main():
    torch.manual_seed(args.seed)
    cfg = RobotEnvCfg()
    for name, value in asdict(settings).items():
        setattr(cfg, name, value)
    cfg.eval_directions = args.directions
    cfg.randomize_friction = args.randomize_friction and not args.evaluate
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.standing_recovery = True
    cfg.strong_push = args.strong_push and args.evaluate is None
    cfg.posture_reward = args.posture_reward and cfg.strong_push
    cfg.wheel_stance = args.wheel_stance and cfg.strong_push
    cfg.turn_push = args.turn_push and cfg.strong_push
    cfg.lateral_catch = args.lateral_catch and cfg.turn_push
    cfg.planted_stance = args.planted_stance and cfg.turn_push
    cfg.push_duration_s = args.push_duration_s
    cfg.wheel_hold, cfg.leg_impedance = args.wheel_hold, args.leg_impedance
    cfg.expanded_leg_actions = cfg.wheel_hold is not None or cfg.leg_impedance is not None
    cfg.push_ceiling_n, cfg.curriculum_steps = args.push_ceiling, args.curriculum_steps
    if args.evaluate:
        cfg.first_push_s, cfg.scheduled_period_s, cfg.scheduled_force = (2., 2.), 2.2, args.force
        if args.viewer:
            cfg.viewer.origin_type = "env"
            cfg.viewer.eye = (1.6, 1.6, 1.15)
            cfg.viewer.lookat = (0., 0., 0.32)
    run = run_directory()
    env = RobotEnv(cfg)
    try:
        if args.evaluate:
            result = evaluate(env, args.force)
            (run / "result.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
        else:
            env.reset()
            train(env, run)
    finally:
        env.close()


if __name__ == "__main__":
    main()
    app.close()
