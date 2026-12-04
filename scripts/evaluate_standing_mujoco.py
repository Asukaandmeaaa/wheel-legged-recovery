"""Evaluate a standing-only checkpoint on the three quarter-turn pulses used in Isaac."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from mujoco_standing import CONTROL_DT, DECIMATION, StandingTest
from recovery_training.standing_task import TARGET_TRACK_M, _leg_geometry


def trial(test, force, heading_deg, turn_deg, target):
    test.reset()
    hold = round(.5 / CONTROL_DT)
    first, duration, period = (round(s / CONTROL_DT) for s in (2., .2, 2.2))
    alive = True
    geometry_ticks = 0
    checkpoints = []
    for tick in range(first + 3 * period):
        if tick >= first:
            index, phase = divmod(tick - first, period)
            if phase == 0:
                angle = math.radians(heading_deg + index * turn_deg)
                test.start_push([math.cos(angle), math.sin(angle)], force, .2)
            if phase == duration:
                test.stable_ticks = geometry_ticks = 0
        for _ in range(DECIMATION):
            test.step()
        if not np.isfinite(test.data.qpos).all() or not np.isfinite(test.data.qvel).all():
            raise FloatingPointError("Nonfinite MuJoCo state")
        alive &= test.tilt <= test.settings.max_tilt_deg and test.data.qpos[2] >= test.settings.min_height_m
        centers, tracks, camber = test.wheel_geometry()
        geometry_ok = (np.linalg.norm(centers - target, axis=1).max() <= .05 and
                       np.abs(tracks - TARGET_TRACK_M).max() <= .05 and camber <= 8.)
        geometry_ticks = geometry_ticks + 1 if alive and test.stable_ticks and geometry_ok else 0
        if tick == first - 1 or (tick >= first and phase == period - 1):
            offsets = test.data.qpos[test.qpos[:12]] - test.rest[:12]
            checkpoints.append(dict(survived=bool(alive), stable=bool(alive and test.stable_ticks >= hold),
                                    wheel_stance=geometry_ticks >= hold, wheel_loads_n=test.loads.mean(axis=0).tolist(),
                                    front_track_m=tracks[0],
                                    rear_track_m=tracks[1], worst_camber_deg=camber,
                                    pose_rms_deg=np.rad2deg(np.mean(offsets**2)**.5)))
    return dict(initial_deg=heading_deg, turn_deg=turn_deg, pre_and_after_pushes=checkpoints,
                survived=bool(alive), all_three_and_pre_stable=all(c["stable"] for c in checkpoints),
                all_three_and_pre_wheel_stance=all(c["wheel_stance"] for c in checkpoints))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--forces", nargs="+", type=float, default=[0, 475, 650, 800, 900])
    parser.add_argument("--directions", type=int, default=16)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.directions < 1 or any(not np.isfinite(f) or f < 0 for f in args.forces):
        parser.error("use positive direction count and finite nonnegative forces")
    torch.set_num_threads(1)
    test = StandingTest(args.checkpoint)
    target = _leg_geometry(torch.device("cpu"), torch.float64)[-1].numpy()
    results = {}
    for force in args.forces:
        cases = [(360 * i / args.directions, turn) for i in range(args.directions) for turn in (-90, 90)]
        rows = [trial(test, force, heading, turn, target) for heading, turn in (cases if force else [(0, 90)])]
        counts = {key: sum(row[key] for row in rows) for key in
                  ("survived", "all_three_and_pre_stable", "all_three_and_pre_wheel_stance")}
        results[f"{force:g}N"] = dict(trials=len(rows), **counts, cases=rows)
        print(force, len(rows), counts, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(checkpoint=str(args.checkpoint), results=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
