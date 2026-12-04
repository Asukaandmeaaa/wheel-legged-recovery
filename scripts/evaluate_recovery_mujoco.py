"""Blind MuJoCo trials for robot's complete recovery controller."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.mujoco_getup_reference import DEFAULT_CHECKPOINT, GetupTest
from scripts.mujoco_standing import NAMES, PHYSICS_DT, mj
from scripts.evaluate_getup_bc import record
from recovery_training.recovery_controller import AIR_LIMIT_S, ANGLE_MARGIN, DT, Phase, SAFETY_NAMES, safety_violations, steady

PLANTED_WHEEL_RADIUS_M = .05


def trunk_contact(test, wrench):
    """Total floor normal force and greatest pre-solve closing speed at trunk contacts."""
    total_force = closing_speed = 0.
    for index, contact in enumerate(test.data.contact):
        g1, g2 = contact.geom
        if test.floor not in (g1, g2) or contact.dist > 0. or contact.efc_address < 0:
            continue
        other = g2 if g1 == test.floor else g1
        if test.model.geom_bodyid[other] == test.base:
            mj.mj_contactForce(test.model, test.data, index, wrench)
            if wrench[0] > 0.:
                total_force += wrench[0]
                closing_speed = max(closing_speed, -test.data.efc_vel[contact.efc_address])
    return total_force, closing_speed


def wheel_slip_speed(test, jacobian, wrench):
    """Load-weighted horizontal speed of each wheel's material points touching the floor."""
    loads = np.zeros(4)
    weighted_speed = np.zeros(4)
    for index, contact in enumerate(test.data.contact):
        g1, g2 = contact.geom
        if test.floor not in (g1, g2) or contact.dist > 0.:
            continue
        body = test.model.geom_bodyid[g2 if g1 == test.floor else g1]
        if body not in test.wheel_bodies:
            continue
        mj.mj_contactForce(test.model, test.data, index, wrench)
        normal = max(0., wrench[0])
        wheel = test.wheel_bodies.index(body)
        mj.mj_jac(test.model, test.data, jacobian, None, contact.pos, body)
        weighted_speed[wheel] += normal * np.linalg.norm(jacobian[:2] @ test.data.qvel)
        loads[wheel] += normal
    return np.divide(weighted_speed, loads, out=np.zeros(4), where=loads >= 1.)


@torch.inference_mode()
def trial(test, bounds, seconds, force=None, heading=0., release=None, followup=False, duration=.2, shape="square",
          initial_pose=None):
    test.reset()
    if initial_pose is not None:
        quat, leg_offsets = initial_pose
        test.data.qpos[3:7] = quat
        test.data.qpos[test.qpos[:12]] += leg_offsets
        mj.mj_forward(test.model, test.data)
    if release is not None:
        test.release(*release)
        test.fsm.phase.fill_(Phase.FALL_DAMPING)
    steps = round(seconds / PHYSICS_DT)
    trace = np.empty((steps, 62))
    phases = np.empty(steps, dtype=int)
    phase_ages = np.empty(steps)
    stride = round(DT / PHYSICS_DT)
    push_step = round(1. / PHYSICS_DT)
    leg_targets = np.empty(((steps + stride - 1) // stride, 12))
    wrench = np.empty(6)
    jacobian = np.empty((3, test.model.nv))
    wheel_slip = np.zeros(4)
    wheel_excursion = 0.
    impact_steps = 0
    unloaded_travel = 0.
    unloaded_velocity_sq = 0.
    unloaded_joint_samples = 0
    settled_ticks = 0
    handed_off = False
    challenge_start = None
    unloaded_work = unloaded_angle = trunk_peak = 0.
    touchdown_speed = None
    for i in range(steps):
        if force is not None and i == push_step:
            wheel_origin = test.data.geom_xpos[test.wheel_cylinders, :2].copy()
            rad = math.radians(heading)
            test.start_push([math.cos(rad), math.sin(rad)], force, duration, shape)
        since_push = (i - push_step) * PHYSICS_DT
        measure_legs = force is not None and 0. <= since_push < 1.
        if measure_legs:
            prior_q = test.data.qpos[test.qpos[:12]].copy()
        test.step()
        if measure_legs:
            delta_q = test.data.qpos[test.qpos[:12]] - prior_q
            unloaded = np.repeat(test.loads[(test.step_index - 1) % stride] < 10., 3)
            work = delta_q * test.data.qfrc_applied[test.dofs[:12]]
            unloaded_work += work[unloaded].clip(min=0.).sum()
            unloaded_angle += np.abs(delta_q[unloaded]).sum()
        if force is not None and 0. <= since_push < 2.:
            trunk_force, closing_speed = trunk_contact(test, wrench)
            trunk_peak = max(trunk_peak, trunk_force)
            if trunk_force > 1. and touchdown_speed is None:
                touchdown_speed = float(closing_speed)
        phases[i] = test.phase
        # Stop at the first fall transition; a later get-up cannot erase a failed standing trial.
        if (force is not None and i == push_step + impact_steps and impact_steps < round(1. / PHYSICS_DT)
                and phases[i] == Phase.STANDING):
            impact_steps += 1
            excursion = test.data.geom_xpos[test.wheel_cylinders, :2] - wheel_origin
            wheel_excursion = max(wheel_excursion, np.linalg.norm(excursion, axis=1).max())
            wheel_slip += wheel_slip_speed(test, jacobian, wrench) * PHYSICS_DT
            lost_load = test.loads[(test.step_index - 1) % stride] < 1.
            swing_velocity = test.data.qvel[test.dofs[:12]].reshape(4, 3)[lost_load]
            unloaded_travel += np.abs(swing_velocity).sum() * PHYSICS_DT
            unloaded_velocity_sq += np.square(swing_velocity).sum()
            unloaded_joint_samples += swing_velocity.size
        if i % stride == 0:
            leg_targets[i // stride] = test.physical_action[0, :12].numpy()
        phase_ages[i] = (test.fsm.age.item() - 1) * DT + ((i % round(DT / PHYSICS_DT)) + 1) * PHYSICS_DT
        record(test, trace[i], wrench)
        handed_off |= phases[i] == Phase.HANDOFF
        if followup and handed_off and challenge_start is None and (i + 1) % round(DT / PHYSICS_DT) == 0:
            state = test.measured_state()
            speed = torch.tensor([np.linalg.norm(trace[i,7:9])])
            loads = torch.from_numpy(trace[i:i+1,58:62])
            quiet = phases[i] == Phase.STANDING and steady(state, speed, loads, test.settings).item()
            settled_ticks = settled_ticks + 1 if quiet else 0
            if settled_ticks >= round(1. / DT):
                angle = math.radians(heading + 90.)
                test.start_push([math.cos(angle), math.sin(angle)], 450., .2)
                challenge_start = i + 1
    if not np.isfinite(trace).all():
        raise RuntimeError("Non-finite simulation state")
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (trace[:, 4]**2 + trace[:, 5]**2), -1, 1)))
    # Build the same stance inputs used by the Isaac adapter.
    state = torch.zeros((steps,38), dtype=torch.float64)
    state[:,0] = torch.from_numpy(trace[:,2])
    state[:,3] = torch.from_numpy(-np.cos(np.radians(tilt)))
    state[:,7:10] = torch.from_numpy(trace[:,10:13])
    still = (phases == Phase.STANDING) & steady(state, torch.from_numpy(np.linalg.norm(trace[:,7:9],axis=1)),
                                                 torch.from_numpy(trace[:,58:62]), test.settings).numpy()
    held = round(.5 / DT)
    control_still = still[stride - 1::stride]
    challenge_pass = None
    if challenge_start is not None:
        end = challenge_start + round(2.2 / PHYSICS_DT)
        challenge_pass = bool(end <= steps and control_still[end//stride-held:end//stride].all()
                              and (phases[challenge_start:end] == Phase.STANDING).all())
    active = (phases == Phase.GETUP) | (phases == Phase.HANDOFF)
    margin = np.minimum(trace[:, 13:25] - bounds[:, 0], bounds[:, 1] - trace[:, 13:25]).min(1)
    airborne = active & (trace[:, 57] < 1)
    ticks = np.arange(1, steps + 1)
    air_s = (ticks - np.maximum.accumulate(np.where(airborne, 0, ticks))) * PHYSICS_DT
    speed = np.abs(trace[:, 29:41]).max(1)
    torque = np.abs(trace[:, 45:57]).max(1)
    flags = safety_violations(*(torch.from_numpy(x) for x in (phases, phase_ages, margin, speed, torque, air_s)))
    violations = [name for name, failed in zip(SAFETY_NAMES, flags.any(0).tolist()) if failed]
    changes = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1]])
    pre_stable = bool(steps >= push_step and still[push_step // 2:push_step].all()) if force is not None else None
    final_stable = bool(len(control_still) >= held and control_still[-held:].all())
    outside_envelope = bool(((tilt > test.settings.max_tilt_deg) | (trace[:, 2] < test.settings.min_height_m)).any())
    push_metrics = {}
    if force is not None:
        standing = phases == Phase.STANDING
        standing_after_push = (ticks > push_step) & standing
        in_air = standing_after_push & (trace[:, 57] < 1.)
        air_ticks = ticks - np.maximum.accumulate(np.where(in_air, 0, ticks))
        max_air = float(air_ticks.max() * PHYSICS_DT)
        impact = slice(push_step, push_step + impact_steps)
        airborne_leg_travel = np.abs(trace[impact, 29:41])[trace[impact, 57] < 1.].sum(0) * PHYSICS_DT
        tick_standing = standing[::stride]
        pairs = (tick_standing[:-1] & tick_standing[1:] & (np.arange(1, len(tick_standing)) * stride >= push_step))
        delta = np.diff(leg_targets, axis=0)
        # Distance immediately retraced by the same joint on the next control tick.
        reversals = .5 * (np.abs(delta[:-1]) + np.abs(delta[1:]) - np.abs(delta[:-1] + delta[1:]))
        pulse_steps = max(1, round(duration / PHYSICS_DT))
        full_window = len(control_still) >= math.ceil((push_step + pulse_steps) / stride) + held
        resisted = bool(full_window and pre_stable and final_stable and standing.all()
                        and not outside_envelope and tilt.max() <= 60. and max_air <= AIR_LIMIT_S + 1e-6)
        push_metrics = dict(
            unloaded_positive_work_j_first_s=float(unloaded_work),
            unloaded_travel_rad_per_joint_first_s=float(unloaded_angle / 12),
            trunk_touchdown_speed_m_s_first_2s=touchdown_speed,
            trunk_peak_normal_force_n_first_2s=float(trunk_peak),
            impact_observed_s=impact_steps * PHYSICS_DT, impact_max_wheel_excursion_m=float(wheel_excursion),
            impact_max_wheel_slip_path_m=float(wheel_slip.max()),
            impact_airborne_travel_rad_per_joint=float(airborne_leg_travel.mean()),
            impact_unloaded_travel_rad_per_joint=float(unloaded_travel / 12),
            impact_unloaded_joint_rms_rad_s=(float(np.sqrt(unloaded_velocity_sq / unloaded_joint_samples))
                                             if unloaded_joint_samples else None),
            impact_unloaded_joint_samples=unloaded_joint_samples,
            resisted_push=resisted,
            planted_resisted_push=bool(resisted and impact_steps == round(1. / PHYSICS_DT)
                                       and wheel_excursion <= PLANTED_WHEEL_RADIUS_M),
            standing_max_air_s=max_air,
            standing_peak_leg_speed_rad_s=float(speed[standing_after_push].max(initial=0.)),
            standing_max_leg_step_rad=float(np.abs(delta[pairs]).max(initial=0.)),
            standing_max_retraced_rad=float(reversals[pairs[:-1] & pairs[1:]].max(initial=0.)))
    return dict(force_n=force, heading_deg=heading if force is not None else None,
                outside_standing_envelope=outside_envelope,
                fell=bool((tilt > 60).any()), final_stable=final_stable, **push_metrics,
                challenge_time_s=None if challenge_start is None else challenge_start * PHYSICS_DT,
                challenge_pass=challenge_pass, pre_push_stable=pre_stable,
                max_tilt_deg=float(tilt.max()), final_tilt_deg=float(tilt[-1]),
                damping=bool((phases == Phase.FALL_DAMPING).any()), getup=bool((phases == Phase.GETUP).any()),
                handoff=bool((phases == Phase.HANDOFF).any()),
                control_safe=not violations if active.any() else None,
                violations=violations,
                transitions=[[round(i * PHYSICS_DT, 3), Phase(phases[i]).name] for i in changes])


def summarize(rows):
    falls = [row for row in rows if row["fell"]]
    active = [row for row in rows if row["control_safe"] is not None]
    pushes = [row for row in rows if row["force_n"] is not None]
    push_metrics = {}
    if pushes:
        full_impact = [row for row in pushes if row["impact_observed_s"] >= 1.]
        push_metrics = dict(resisted_push=sum(row["resisted_push"] for row in pushes),
                            planted_resisted_push=sum(row["planted_resisted_push"] for row in pushes),
                            full_impact_windows=len(full_impact),
                            mean_max_wheel_excursion_m_full_window=(float(np.mean([r["impact_max_wheel_excursion_m"]
                                for r in full_impact])) if full_impact else None),
                            standing_max_air_s=max(row["standing_max_air_s"] for row in pushes),
                            standing_peak_leg_speed_rad_s=max(row["standing_peak_leg_speed_rad_s"] for row in pushes),
                            standing_max_leg_step_rad=max(row["standing_max_leg_step_rad"] for row in pushes))
    return dict(trials=len(rows), outside_standing_envelope=sum(row["outside_standing_envelope"] for row in rows),
                final_stable=sum(row["final_stable"] for row in rows), **push_metrics,
                fell=len(falls), fell_damping=sum(row["damping"] for row in falls),
                fell_getup=sum(row["getup"] for row in falls),
                fell_handoff_stable=sum(row["handoff"] and row["final_stable"] for row in falls),
                fell_self_righted_stable=sum(row["damping"] and not row["getup"] and row["handoff"]
                                             and row["final_stable"] for row in falls),
                fell_control_safe=sum(row["control_safe"] is True for row in falls),
                damping=sum(row["damping"] for row in rows), getup=sum(row["getup"] for row in rows),
                controlled=len(active), control_safe=sum(row["control_safe"] for row in active),
                safe_handoff_stable=sum(row["control_safe"] and row["handoff"] and row["final_stable"]
                                        for row in active),
                challenges=sum(row["challenge_time_s"] is not None for row in rows),
                challenges_passed=sum(row["challenge_pass"] is True for row in rows),
                violations={name:sum(name in row["violations"] for row in rows) for name in SAFETY_NAMES})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--early-protection", action="store_true", help="use the same early protection as interactive replay")
    p.add_argument("--standing-checkpoint", type=Path, help="override the bundled standing actor")
    p.add_argument("--forces", nargs="*", type=float, default=[475., 700., 950., 1200.])
    p.add_argument("--directions", type=int, default=16)
    p.add_argument("--offset-deg", type=float, default=0.)
    p.add_argument("--drops", type=int, default=0)
    p.add_argument("--seed", type=int, default=308041)
    p.add_argument("--followup", action="store_true", help="apply 450 N after one second of stable handoff")
    p.add_argument("--seconds", type=float, default=15.)
    p.add_argument("--duration", type=float, default=.2, help="duration of the initial horizontal pulse in seconds")
    p.add_argument("--shape", choices=("square", "half-sine"), default="square", help="initial push waveform")
    p.add_argument("--friction", type=float, help="uniform sliding friction coefficient for the push trials")
    p.add_argument("--vary-setup", action="store_true",
                   help="jitter each heading and vary friction, push height, initial orientation and leg angles")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.friction is not None and (not math.isfinite(args.friction) or args.friction <= 0):
        p.error("push friction must be finite and positive")
    if args.friction is not None and args.vary_setup:
        p.error("choose fixed friction or --vary-setup")
    if not math.isfinite(args.seconds) or round(args.seconds / PHYSICS_DT) < 1:
        p.error("duration must cover at least one physics step")
    if not math.isfinite(args.duration) or round(args.duration / PHYSICS_DT) < 1:
        p.error("the initial push must cover at least one physics step")
    if args.directions < 1 or any(not math.isfinite(f) or f < 0 for f in args.forces):
        p.error("use a positive direction count and finite nonnegative forces")
    torch.set_num_threads(1)
    test = GetupTest(args.checkpoint, args.standing_checkpoint, early_protection=args.early_protection)
    if args.friction is not None:
        test.model.geom_friction[:, 0] = args.friction
    bounds = test.model.jnt_range[[test.model.joint(n).id for n in NAMES[:12]]]
    rng = np.random.default_rng(args.seed)
    results = []
    summaries = {}
    for force in args.forces:
        group = []
        for i in range(args.directions):
            heading = args.offset_deg + i * 360 / args.directions
            pose, setup = None, {}
            if args.vary_setup:
                heading += rng.uniform(-.5, .5) * 360 / args.directions
                friction = rng.uniform(.6, 1.)
                test.model.geom_friction[:, 0] = friction
                test.push_height_m = rng.uniform(.05, .15)
                rpy = rng.uniform([-2., -2., -20.], [2., 2., 20.])
                quat = np.empty(4)
                mj.mju_euler2Quat(quat, np.radians(rpy[::-1]).copy(), "zyx")
                offsets = rng.uniform(-.025, .025, 12)
                pose = quat, offsets
                setup = dict(friction=friction, push_height_m=test.push_height_m,
                             initial_rpy_deg=rpy.tolist(), initial_leg_offsets_rad=offsets.tolist())
            row = trial(test, bounds, args.seconds, force, heading, followup=args.followup,
                        duration=args.duration, shape=args.shape, initial_pose=pose)
            group.append(dict(**row, **setup))
        results.extend(group)
        summaries[f"{force:g}N"] = summarize(group)
    for _ in range(args.drops):
        test.push_height_m = .10
        angles = rng.uniform([-180,-30,-180],[180,30,180])
        # Compose yaw * pitch * roll (extrinsic xyz / intrinsic ZYX).
        quat = np.empty(4)
        mj.mju_euler2Quat(quat, np.radians(angles[::-1]).copy(), "zyx")
        q = rng.uniform(bounds[:,0]+ANGLE_MARGIN, bounds[:,1]-ANGLE_MARGIN)
        friction = rng.uniform(.6, 1.)
        test.model.geom_friction[:, 0] = friction
        row = trial(test, bounds, args.seconds, heading=float(rng.uniform(0.,360.)), release=(quat,q), followup=args.followup)
        results.append(dict(roll_pitch_yaw_deg=angles.tolist(),joint_angles_rad=q.tolist(),friction=friction,**row))
    if args.drops:
        summaries["drop"] = summarize(results[-args.drops:])
    print(json.dumps(summaries, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(settings=vars(args), standing_step=test.actor.standing_step, standing_config=asdict(test.settings),
                  summary=summaries, trials=results)
    args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
