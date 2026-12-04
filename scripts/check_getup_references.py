"""Replay MuJoCo reference slices from their measured states in Isaac and audit the transfer."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.getup_reference import make_config, read_checkpoint, report_json
from recovery_training.checkpoint import policy_format
from recovery_training.getup_references import load_references, reference_digest


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--base", type=Path, default=ROOT / "runs/standing/model_30000.pt")
    p.add_argument("--phases", type=float, nargs="+", default=[0., .5, .75],
                   help="fractions [0, 1) of each clip to start from")
    p.add_argument("--handoff-seconds", type=float, default=2.5, help="78K test after full clips only")
    p.add_argument("--seed", type=int, default=104729)
    args = p.parse_args()
    if any(not 0 <= f < 1 for f in args.phases) or not math.isfinite(args.handoff_seconds) or args.handoff_seconds < .6:
        p.error("phases must be in [0, 1); handoff must cover a 0.1 s blend and a 0.5 s hold")
    return args


def orientation_error(a, b):
    # Quaternion distance is independent of the sign of a unit quaternion.
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    chord = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    return np.degrees(4. * np.arcsin(np.clip(chord / 2, 0., 1.)))


def tilt_deg(root):
    x, y = root[..., 4], root[..., 5]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x*x + y*y), -1., 1.)))


def measure_segment(trace, low, high, limits, dt, *, rotation_steps=None):
    """Row 0 is the initial state; rows 1 onward are post-integration 5 ms samples."""
    root, q, qd, tau, normal, wheels = unpack(trace)
    q = q[:, :12]
    margin = np.minimum(q - low, high - q).min(axis=1)
    # Contact and applied torque need a physics step before they are meaningful.
    in_air = normal[1:] < 1.
    consecutive = 0
    air_steps = []
    for lifted in in_air:
        consecutive = consecutive + 1 if lifted else 0
        air_steps.append(consecutive)
    horizontal_speed = np.linalg.norm(root[1:, 10:12], axis=1)
    if rotation_steps is not None:
        horizontal_speed[rotation_steps:] = 0.
    rotation = np.r_[0., np.cumsum(horizontal_speed, dtype=np.float64) * dt]
    excursion = np.maximum.accumulate(q, axis=0) - np.minimum.accumulate(q, axis=0)
    curves = dict(min_margin_deg=np.degrees(margin), max_leg_speed_rad_s=np.abs(qd[:, :12]).max(1),
                  max_leg_torque_nm=np.r_[0., np.abs(tau[1:]).max(1)],
                  max_air_s=np.r_[0., np.array(air_steps) * dt],
                  max_joint_excursion_deg=np.degrees(excursion.max(1)),
                  max_body_roll_path_deg=np.degrees(rotation))
    metrics, exceeded = {}, {}
    rotation_budget = min(limits["max_body_roll_path_deg"], float(tilt_deg(root[0])) + 45.)
    for key, values in curves.items():
        minimum = key == "min_margin_deg"
        metrics[key] = float(values.min() if minimum else values.max())
        bound = rotation_budget if key == "max_body_roll_path_deg" else limits[key]
        failures = values < bound - 1e-5 if minimum else values > bound + 1e-5
        idx = np.flatnonzero(failures)
        if len(idx):
            exceeded[key] = round(float(idx[0]) * dt, 6)
    steady = ((tilt_deg(root) < 15.) & (root[:, 2] > .33) & (np.linalg.norm(root[:, 7:9], axis=1) < .2)
              & (np.linalg.norm(root[:, 10:13], axis=1) < .5) & (wheels >= 10.).all(1))
    hold = round(.5 / dt)
    duration = len(trace) - 1
    return dict(duration_s=duration * dt, max_or_min=metrics, first_violation_s=exceeded,
                getup_rotation_budget_deg=rotation_budget if rotation_steps != 0 else None,
                passed_limits=not exceeded, start_tilt_deg=float(tilt_deg(root[0])),
                end_tilt_deg=float(tilt_deg(root[-1])), end_height_m=float(root[-1, 2]),
                stable_last_half_second=bool(duration >= hold and steady[-hold:].all()))


def unpack(trace):
    # Measured channels in capture(). All joints use the manifest's canonical ordering.
    return trace[..., :13], trace[..., 13:29], trace[..., 29:45], trace[..., 45:57], trace[..., 57], trace[..., 58:62]


def discrepancy(actual, root, q, qd):
    measured, pos, vel, *_ = unpack(actual)
    return dict(root_position_m=float(np.linalg.norm(measured[..., :3] - root[..., :3], axis=-1).max()),
                root_orientation_deg=float(orientation_error(measured[..., 3:7], root[..., 3:7]).max()),
                root_linear_velocity_m_s=float(np.linalg.norm(measured[..., 7:10] - root[..., 7:10], axis=-1).max()),
                root_angular_velocity_rad_s=float(np.linalg.norm(measured[..., 10:13] - root[..., 10:13], axis=-1).max()),
                leg_position_deg=float(np.degrees(np.abs(pos[..., :12] - q[..., :12])).max()),
                wheel_position_rad=float(np.abs(pos[..., 12:] - q[..., 12:]).max()),
                joint_velocity_rad_s=float(np.abs(vel - qd).max()))


def capture(env, initial=False):
    """For initial integrity, read raw solver state rather than Isaac's last written state cache."""
    import torch
    from isaaclab.utils.math import quat_apply
    d = env.robot.data
    if initial:
        view = env.robot.root_physx_view
        pose = view.get_root_transforms()
        quat = pose[:, [6, 3, 4, 5]]
        velocity = view.get_root_velocities().clone()
        radius = quat_apply(quat.contiguous(), d.body_com_pos_b[:, 0].contiguous())
        velocity[:, :3] -= torch.linalg.cross(velocity[:, 3:6], radius)
        root = torch.cat((pose[:, :3], quat, velocity), 1)
        q, qd = view.get_dof_positions(), view.get_dof_velocities()
    else:
        root = d.root_link_state_w.clone()
        q, qd = d.joint_pos, d.joint_vel
    root[:, :3] -= env.scene.env_origins
    normal = env.scene.sensors["all_contacts"].data.net_forces_w[:, :, 2].sum(1, keepdim=True)
    wheels = torch.stack([env.scene.sensors[name].data.force_matrix_w_history[:, :, 0, 0, 2].amax(1)
                          for name in ("FL", "FR", "RL", "RR")], 1)
    return torch.cat((root, q[:, (env.leg_ids + env.wheel_ids)], qd[:, (env.leg_ids + env.wheel_ids)],
                      d.applied_torque[:, env.leg_ids], normal, wheels), 1)


def replay(env, clips, variants, duration):
    import torch
    from recovery_training.environment import RobotEnv
    from recovery_training.getup_policy import TO_ENV
    from recovery_training.standing_task import physical_state

    from isaaclab.utils.math import quat_apply_inverse
    from torch.nn.utils.rnn import pad_sequence
    from recovery_training.recovery_controller import BLEND_TICKS

    ids = env.robot._ALL_INDICES
    phase = torch.tensor([s for _, s in variants], device=env.device)
    selected = [clips[i] for i, _ in variants]
    ends = phase.new_tensor([len(c["action"]) - 1 for c in selected])
    remaining = ends - phase
    full = torch.tensor([c["kind"] == "full" for c in selected], device=env.device)
    handoff = int(math.ceil(duration / env.step_dt))
    steps = int((remaining + full * handoff).max())
    env.reset()
    def table(key):
        return pad_sequence([torch.as_tensor(c[key], device=env.device) for c in selected], batch_first=True)
    root, pos, vel, actions = (table(key) for key in ("root_state","joint_pos","joint_vel","action"))
    restore = root[ids, phase].clone()
    restore[:,:3] += env.scene.env_origins
    env.robot.write_root_link_state_to_sim(restore, env_ids=ids)
    env.robot.write_joint_state_to_sim(pos[ids,phase],vel[ids,phase],joint_ids=env.leg_ids+env.wheel_ids,env_ids=ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    for offset in range(4,0,-1):
        t = (phase - offset).clamp_min(0)
        pose = root[ids,t]
        state = pose.new_zeros((env.num_envs,38))
        gravity = torch.zeros_like(pose[:,:3])
        gravity[:,2] = -1.
        state[:,1:4] = quat_apply_inverse(pose[:,3:7],gravity)
        state[:,7:10] = quat_apply_inverse(pose[:,3:7],pose[:,10:13])
        state[:,10:22] = pos[ids,t,:12] - env.rest
        state[:,22:34] = vel[ids,t,:12]
        env.fsm.action = torch.where((t > 0)[:,None],actions[ids,(t-1).clamp_min(0)],0.)
        env.fsm.past = torch.where((phase >= offset)[:,None], env.fsm.observation(state), env.fsm.past)
    env.fsm.action = torch.where((phase > 0)[:,None],actions[ids,(phase-1).clamp_min(0)],0.)
    initial_previous = env.fsm.action.cpu().numpy().copy()
    trace = [capture(env, initial=True)]
    last = actions[ids,ends-1]
    for k in range(steps):
        history = env.fsm.observation(physical_state(env))
        env.fsm.past = history
        t = torch.minimum(phase + k, ends)
        reference = actions[ids,t]
        alpha = ((k - remaining + 1) / BLEND_TICKS).clamp(0., 1.)[:, None]
        standing = torch.lerp(last, env.base(history), alpha)
        action = torch.where((k < remaining)[:, None], reference, standing)
        # Rows belonging to finished partials are ignored by the audit.
        action = torch.where(((k < remaining) | full)[:, None], action, 0.)
        env.fsm.action = action
        env.actions.copy_(action[:, TO_ENV])
        env.robot.set_joint_velocity_target(torch.zeros_like(env.rest), joint_ids=env.leg_ids)
        for _ in range(env.cfg.decimation):
            RobotEnv._apply_action(env)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
            trace.append(capture(env))
    return torch.stack(trace).cpu().numpy(), initial_previous


def main(args):
    import torch
    from recovery_training.getup_reference_env import ReferenceGetupEnv
    from recovery_training.getup_policy import load_controller, STANDING_FORMAT

    clips = load_references(args.references)
    manifest = json.loads(args.references.read_text())
    variants = []
    for i, clip in enumerate(clips):
        last = len(clip["action"]) - 1
        starts = sorted({int(f * last) for f in args.phases})
        variants.extend((i, s) for s in starts)
    args.num_envs = len(variants)
    base = read_checkpoint(args.base)
    if policy_format(base) != STANDING_FORMAT:
        raise ValueError("expected a robot standing actor")
    args.output.mkdir(exist_ok=False, parents=True)
    env = ReferenceGetupEnv(make_config(args), load_controller(base), scenario="standing")
    try:
        with torch.inference_mode():
            rows, previous = replay(env, clips, variants, args.handoff_seconds)
        bounds = env.bounds[0].cpu().numpy()
        report = dict(manifest=str(args.references.resolve()), reference_sha256=reference_digest(args.references),
                      dt=env.step_dt, physics_dt=env.physics_dt, limits=manifest["screening"],
                      half_second_stability="tilt <15 deg, height >.33 m, planar speed <.2 m/s, angular speed <.5 rad/s, each wheel >=10 N",
                      records=[])
        for j, (i, start) in enumerate(variants):
            clip = clips[i]
            n = len(clip["root_state"]) - 1 - start
            end = n * env.cfg.decimation
            sample = rows[:end + 1:env.cfg.decimation, j]
            sources = (clip[k][start:] for k in ("root_state", "joint_pos", "joint_vel"))
            drift = discrepancy(sample, *sources)
            initial = discrepancy(sample[0], *(clip[k][start] for k in ("root_state", "joint_pos", "joint_vel")))
            prev = clip["action"][start - 1] if start else np.zeros(16)
            initial["previous_action_max_abs"] = float(np.abs(previous[j] - prev).max())
            reference = measure_segment(rows[:end + 1, j], *bounds.T, manifest["screening"], env.physics_dt)
            rec = dict(file=manifest["clips"][i]["file"], side=clip["side"], kind=clip["kind"], start_frame=start,
                       initial_readback_error=initial, state_restored=all(v <= 1e-3 for v in initial.values()),
                       max_reference_error=drift, reference=reference,
                       source_end_tilt_deg=float(tilt_deg(clip["root_state"][-1])))
            if clip["kind"] == "full":
                stop = end + int(math.ceil(args.handoff_seconds / env.step_dt)) * env.cfg.decimation
                rec["handoff_78k"] = measure_segment(rows[end:stop + 1, j], *bounds.T,
                                                    manifest["screening"], env.physics_dt, rotation_steps=0)
                rec["whole_trial"] = measure_segment(rows[:stop + 1, j], *bounds.T,
                                                     manifest["screening"], env.physics_dt, rotation_steps=end)
                rec["safe_stable_handoff"] = (rec["state_restored"] and rec["whole_trial"]["passed_limits"]
                                              and rec["handoff_78k"]["stable_last_half_second"])
            report["records"].append(rec)
            print(f"{clip['side']} {clip['kind']} frame {start}: Isaac end tilt "
                  f"{reference['end_tilt_deg']:.1f} deg, limits passed = {reference['passed_limits']}", flush=True)
        report_json(args.output / "result.json", report)
        print(args.output / "result.json", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    args = arguments()
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        main(args)
    finally:
        app.close()
