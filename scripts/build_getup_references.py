"""Refit fallen robot keyframes by constrained shooting on the MuJoCo training robot.

Only the uninterrupted validated part of a physical rollout may enter the corpus.
No root pose, velocity, motor gain or contact parameter is edited during the motion.
"""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.mujoco_standing import CONTROL_DT, DECIMATION, NAMES, PHYSICS_DT, StandingTest, load_controller, mj

SIDE_INPUT = ROOT / "runs/keyframe_isaac_WXCZHj"
BACK_INPUT = ROOT / "runs/inverted_expert_HtaSQu"
SOURCES = {"back": BACK_INPUT / "low_roll_back.npz",
           **{s: SIDE_INPUT / f"isaac_best_{s}.npz" for s in ("left", "right")}}
# Screening thresholds for simulated references. Actual hardware limits require calibration.
BOUNDS = dict(min_margin_deg=5., max_leg_speed_rad_s=16., max_leg_torque_nm=150.,
              max_air_s=.04, max_joint_excursion_deg=160., max_body_roll_path_deg=202.)
RELEASES = {side: (0., -7., -3., -1., 1., 3., 7.) for side in SOURCES}
SIM = None
STARTS = {}


def setup():
    global SIM
    SIM = StandingTest(None)
    SIM.bounds = SIM.model.jnt_range[[SIM.model.joint(n).id for n in NAMES[:12]]]
    SIM.state_spec = mj.mjtState.mjSTATE_INTEGRATION
    for side, releases in RELEASES.items():
        for jitter in releases:
            SIM.reset_fallen(side, jitter)
            buf = np.empty(mj.mj_stateSize(SIM.model, SIM.state_spec))
            mj.mj_getState(SIM.model, SIM.data, buf, SIM.state_spec)
            STARTS[side, jitter] = buf


def restore(side, jitter):
    s = SIM
    s.reset()
    mj.mj_setState(s.model, s.data, STARTS[side, jitter], s.state_spec)
    mj.mj_forward(s.model, s.data)


def raw_targets(side, rest):
    with np.load(SOURCES[side], allow_pickle=False) as f:
        return rest + .25 * f["canonical_action"][:, :12]


def seed(side):
    # Front left + front right coordinates. The rear pair is mirrored in the robot URDF.
    raw = raw_targets(side, SIM.rest[:12])
    sampled = np.linspace(0, len(raw) - 1, 5).round().astype(int)[1:-1]
    return raw[sampled, :6]


def snapshot(s):
    d = s.data
    rot = d.xmat[s.base].reshape(3, 3)
    return (np.r_[d.qpos[:7], d.qvel[:3], rot @ d.qvel[3:6]],
            d.qpos[s.qpos].copy(), d.qvel[s.dofs].copy())


def margin(q):
    lo, hi = SIM.bounds.T
    return np.degrees(np.minimum(q - lo, hi - q).min())


def body_tilt(quat):
    _, x, y, _ = quat
    return math.degrees(math.acos(np.clip(1 - 2 * (x*x + y*y), -1, 1)))


def simulate(task, capture=False):
    side, jitter, keyframes, rate, dwell = task
    s = SIM
    restore(side, jitter)
    d = s.data
    q0 = d.qpos[s.qpos[:12]]
    previous = q0.copy()
    low, high = s.bounds.T
    tilt0 = body_tilt(d.qpos[3:7])
    minimum, maximum = q0.copy(), q0.copy()
    air = roll_path = 0.
    metrics = dict(min_margin_deg=margin(q0), max_leg_speed_rad_s=float(abs(d.qvel[s.dofs[:12]]).max()),
                   max_leg_torque_nm=0., max_air_s=0., max_joint_excursion_deg=0., max_body_roll_path_deg=0.)
    initial_margin = metrics["min_margin_deg"]
    best_score, best_frames, best_tilt = -1e3, 0, tilt0
    accepted_metrics = {}
    wrench = np.zeros(6)
    rotation_budget = min(BOUNDS["max_body_roll_path_deg"], tilt0 + 45.)
    snapshots, acts = [], []
    if capture:
        snapshots.append(snapshot(s))
    def reject():
        if metrics["min_margin_deg"] < BOUNDS["min_margin_deg"]:
            return "min_margin_deg"
        for key in list(BOUNDS)[1:]:
            bound = rotation_budget if key == "max_body_roll_path_deg" else BOUNDS[key]
            if metrics[key] > bound + 1e-7:
                return key
        return None
    reason = reject()
    full = False
    standing_ticks = 0
    completed = 0
    signed_progress = tilt0
    # Last stage holds the project's standing reference while the mechanism settles.
    goals = [np.r_[frame, -frame] if len(frame) == 6 else np.asarray(frame) for frame in keyframes] + [s.rest[:12]]
    if any(g.shape != (12,) or not np.isfinite(g).all() for g in goals):
        raise ValueError("Keyframe must have 6 mirrored or 12 independent finite joint angles.")
    for goal, ticks in zip(goals, (*dwell, 110)):
        if reason or full:
            break
        target = np.clip(goal, low + np.deg2rad(12.), high - np.deg2rad(12.))
        for _ in range(ticks):
            if reason or full:
                break
            previous += np.clip(target - previous, -rate * CONTROL_DT, rate * CONTROL_DT)
            # Bound the command to poses allowed by the same soft target margin.
            command = np.clip(previous, low + np.deg2rad(5.), high - np.deg2rad(5.))
            s.action[0, :12].numpy()[:] = (command - s.rest[:12]) * 4
            s.action[0, 12:].zero_()
            for _ in range(DECIMATION):
                s.step()
                q = d.qpos[s.qpos[:12]]
                minimum, maximum = np.minimum(minimum, q), np.maximum(maximum, q)
                tilt = body_tilt(d.qpos[3:7])
                # Integrate world horizontal angular speed, accounting for yaw and changes in pitch.
                w, x, y, z = d.qpos[3:7]
                body_up = np.array([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)])
                omega = d.qvel[3:6]
                horizontal_omega = math.sqrt(max(0., omega @ omega - (body_up @ omega)**2))
                roll_path += math.degrees(horizontal_omega * PHYSICS_DT)
                normal = 0.
                for j, c in enumerate(d.contact):
                    if s.floor in c.geom and c.dist <= 0.:
                        mj.mj_contactForce(s.model, d, j, wrench)
                        normal += max(0., wrench[0])
                        if normal >= 1.:
                            break
                air = 0. if normal >= 1. else air + PHYSICS_DT
                sample = (margin(q), abs(d.qvel[s.dofs[:12]]).max(), abs(d.qfrc_applied[s.dofs[:12]]).max(),
                          air, np.degrees(maximum - minimum).max(), roll_path)
                for k, v in zip(BOUNDS, sample):
                    metrics[k] = float(min(metrics[k], v) if k == "min_margin_deg" else max(metrics[k], v))
                reason = reject()
                if reason:
                    break
            if reason:
                break
            completed += 1
            if capture:
                acts.append(s.action.numpy()[0].copy())
                snapshots.append(snapshot(s))
            # A useful prefix ends with measurable progress and limited residual angular momentum.
            angular = np.linalg.norm(d.qvel[3:6])
            signed_progress = min(signed_progress, tilt)
            score = (tilt0 - tilt - 5. * angular + 8. * min(.5, d.qpos[2])
                     + min(3., completed * .03))
            if completed >= 12 and tilt0 - tilt >= 12. and score > best_score:
                best_frames, best_score, best_tilt = completed + 1, float(score), tilt
                accepted_metrics = metrics.copy()
            at_standing_pose = np.abs(d.qpos[s.qpos[:12]] - s.rest[:12]).max() < .65
            steady = s.stable_ticks > 0 and d.qpos[2] > .36 and at_standing_pose
            standing_ticks = standing_ticks + 1 if steady else 0
            if standing_ticks >= 25:
                full = True
                best_frames, best_score, best_tilt = completed + 1, 220. + max(0., 10. - tilt), tilt
                accepted_metrics = metrics.copy()
    # Penalty softens search ranking even before a useful candidate is found.
    rank = best_score if best_frames else (tilt0 - signed_progress - 50. + min(5., completed * .1))
    result = dict(side=side, jitter_deg=jitter, rank=rank, initial_margin_deg=initial_margin,
                  initial_tilt_deg=tilt0, best_tilt_deg=best_tilt, best_frames=best_frames,
                  valid_control_steps=completed, full=full, first_rejection=reason, steady_at_end_ticks=standing_ticks,
                  first_rejection_at_s=(s.step_index * PHYSICS_DT if reason else None),
                  accepted_prefix=accepted_metrics, rotation_budget_deg=rotation_budget,
                  **metrics)
    if capture:
        return result, snapshots, acts
    return result


def to_record(task, audit):
    _, _, goals, rate, dwell = task
    return dict(**audit, keyframes=np.asarray(goals).tolist(), rate_rad_s=rate, dwell_ticks=list(dwell))


def save_reference(out, task, audit):
    result, rows, acts = simulate(task, capture=True)
    assert result["best_frames"] == audit["best_frames"] and result["full"] == audit["full"]
    count = audit["best_frames"]
    # Drop the first failed interval and any transient after the selected end state.
    root, q, qd = (np.asarray(a, dtype=np.float32) for a in zip(*rows[:count]))
    actions = np.asarray(acts[:count-1] + [acts[count-2]], dtype=np.float32)
    side = task[0]
    kind = "full" if audit["full"] else "partial"
    np.savez_compressed(out / f"{side}.npz", root_state=root, joint_pos=q, joint_vel=qd,
                        action=actions, joint_names=np.asarray(NAMES), dt=CONTROL_DT, side=side, kind=kind)
    return dict(file=f"{side}.npz", side=side, kind=kind, frames=count, initial_tilt_deg=audit["initial_tilt_deg"],
                end_tilt_deg=audit["best_tilt_deg"], release_jitter_deg=task[1],
                substep_screen=audit["accepted_prefix"], rotation_budget_deg=audit["rotation_budget_deg"])


def verify_handoff(task, clip, out, controller):
    """Replay the saved commands, then transfer directly to 78K for three seconds."""
    side, jitter, *_ = task
    s = SIM
    s.actor = controller
    try:
        restore(side, jitter)
        with np.load(out / clip["file"], allow_pickle=False) as data:
            for action in data["action"][:-1]:
                s.update_policy()  # record measured state and preceding command in 78K history
                s.actor = None
                s.action = torch.from_numpy(action[None].copy())
                for _ in range(DECIMATION):
                    s.step()
                s.actor = controller
        # Restart the standing hold timer at transfer. Criterion checks every 20 ms.
        s.stable_ticks = 0
        hold = 0
        lows, speeds, torques = [], [], []
        for _ in range(round(3. / CONTROL_DT)):
            for _ in range(DECIMATION):
                s.step()
                lows.append(margin(s.data.qpos[s.qpos[:12]]))
                speeds.append(abs(s.data.qvel[s.dofs[:12]]).max())
                torques.append(abs(s.data.qfrc_applied[s.dofs[:12]]).max())
            hold = hold + 1 if s.stable_ticks and s.data.qpos[2] > .33 else 0
        return dict(standing_at_3s=hold >= 25, final_tilt_deg=float(s.tilt), final_height_m=float(s.data.qpos[2]),
                    min_margin_deg=float(min(lows)), max_leg_speed_rad_s=float(max(speeds)),
                    max_leg_torque_nm=float(max(torques)), final_four_wheel_hold_s=hold * CONTROL_DT)
    finally:
        s.actor = None


def task_from_row(row):
    row = row.get("selected", row)
    side = row["side"]
    goals = np.asarray(row["keyframes"])
    rate, dwell = float(row["rate_rad_s"]), tuple(row["dwell_ticks"])
    if side not in RELEASES or row.get("jitter_deg", RELEASES[side][0]) != RELEASES[side][0]:
        raise ValueError("Candidate must use this side's declared search release.")
    if (goals.shape not in ((3, 6), (3, 12)) or not np.isfinite(goals).all()
            or not 0. < rate <= 10. or len(dwell) != 3 or not all(isinstance(n, int) and 0 < n <= 500 for n in dwell)):
        raise ValueError("Invalid keyframes, slew rate or dwell times in supplied candidates.")
    return side, RELEASES[side][0], goals, rate, dwell


def search(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"Output must be a new or empty directory: {out}")
    torch.set_num_threads(1)
    setup()
    candidates = [task_from_row(r) for r in json.loads(args.candidates.read_text())] if args.candidates else []
    standing = ROOT / "runs/turn_push_92k_s42/model_78000.pt"
    controller = load_controller(torch.load(standing, map_location="cpu", weights_only=True)).eval()
    rows = []
    clips = []
    source = {k: str(v.relative_to(ROOT)) for k, v in SOURCES.items()}
    manifest = dict(version=1, dt=CONTROL_DT, clips=clips, screening=BOUNDS, sources=source, standing_checkpoint=str(standing.relative_to(ROOT)),
                    max_rotation="integral of horizontal angular speed <= min(initial tilt + 45 deg, 202 deg)",
                    min_floor_load_n=1., physics_dt=PHYSICS_DT, full_hold_s=.5,
                    full_criterion="height > .36m, tilt < 15 degrees, all wheels >= 10N, xy speed < .2m/s, "
                                   "angular speed < .5rad/s, all leg joints within .65 rad of nominal for .5s",
                    release="Original viewer 2s passive drop at .70m. Auditing starts at the measured, settled state.",
                    state_convention="Link origin linear and angular velocities in world; quaternion wxyz. "
                                     "Row i precedes action i; final row repeats previous action.")
    def publish():
        (out / "manifest.json.tmp").write_text(json.dumps(manifest, indent=2) + "\n")
        (out / "manifest.json.tmp").replace(out / "manifest.json")
    rng = np.random.default_rng(args.seed)
    # Workers inherit the compiled model and settled snapshot data, no GPU or viewer.
    with mp.get_context("fork").Pool(args.workers) as pool, (out / "trials.jsonl").open("w") as log:
        for side in ("left", "right", "back"):
            front = seed(side)
            prior = np.concatenate((front, -front), axis=1)
            mean = prior.copy()
            spread = np.tile([.45, .95, .8], (3, 4))
            best_task = best_result = None
            for g in range(1 if args.candidates else args.generations):
                tasks = [t for t in candidates if t[0] == side]
                if args.candidates and not tasks:
                    break
                for i in range(0 if args.candidates else args.population):
                    # Include the original asymmetry, inverted support-side ordering, and alternatives.
                    center = mean if i % 5 else prior
                    goals = rng.normal(center, spread)
                    if i == 0:
                        goals = mean.copy()
                    if i % 8 == 2:
                        goals = -goals.reshape(3, 4, 3)[:, [1, 0, 3, 2]].reshape(3, 12)
                    rate = float(rng.uniform(.9, 4.25))
                    dwell = tuple(int(t) for t in rng.integers(28, 52, size=3))
                    if best_task and i == 1:
                        goals, rate, dwell = best_task[2:]
                    tasks.append((side, RELEASES[side][0], goals, rate, dwell))
                results = pool.map(simulate, tasks, chunksize=2)
                order = np.argsort([r["rank"] for r in results])[::-1]
                for task, result in zip(tasks, results):
                    log.write(json.dumps(to_record(task, result)) + "\n")
                log.flush()
                top = order[0]
                if best_result is None or results[top]["rank"] > best_result["rank"]:
                    best_task, best_result = tasks[top], results[top]
                if not args.candidates:
                    elite = np.array([tasks[i][2] for i in order[:max(3, args.population // 8)]])
                    mean = elite.mean(axis=0)
                    spread = np.maximum(elite.std(axis=0), np.tile([.15, .32, .30], 4))
                print(side, g + 1, best_result["best_frames"], round(best_result["best_tilt_deg"], 1),
                      best_result["full"], flush=True)
            if best_result and best_result["best_frames"]:
                clip = save_reference(out, best_task, best_result)
                if clip["kind"] == "full":
                    clip["handoff_78k"] = verify_handoff(best_task, clip, out, controller)
                clips.append(clip)
                sensitivity = []
                for jitter in RELEASES[side][1:]:
                    trial = (side, jitter, *best_task[2:])
                    result = simulate(trial)
                    sensitivity.append(to_record(trial, result))
                rows.append(dict(selected=to_record(best_task, best_result), sensitivity=sensitivity))
                (out / "selected.json").write_text(json.dumps(rows, indent=2) + "\n")
                publish()
    publish()
    if not clips:
        raise SystemExit("No useful validated segment found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, help="Revalidate a JSON array of candidate rows or selected.json.")
    parser.add_argument("--seed", type=int, default=1047)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=4)
    args = parser.parse_args()
    if min(args.workers, args.generations) < 1 or args.population < 4:
        parser.error("Need positive worker/generation count and population >=4.")
    search(args)
