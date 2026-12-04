"""Supervise a fresh robot get-up actor on recorded expert commands at 50 Hz."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "references/go2w-supermimic")]
from recovery_training.checkpoint import policy_format
from recovery_training.getup_bc import (
    DT, Examples, clip_examples, imitation_loss, leg_geometry, perturb_previous_commands,
)
from recovery_training.getup_policy import STANDING_FORMAT, load_controller
from recovery_training.getup_reference_policy import BC_FORMAT, TARGET_SLEW, decode_getup, make_reference_actor
from recovery_training.getup_references import load_references, reference_digest


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path,
                        default=ROOT / "runs/getup_b_references_20261126/manifest.json")
    parser.add_argument("--base", type=Path, help="standing controller (default: the one audited with the clips)")
    parser.add_argument("--epochs", type=int, default=10000, help="complete passes over the demonstration intervals")
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate, cosine-decayed to 1%%")
    parser.add_argument("--history-noise-rad", type=float, default=.025,
                        help="std of leg target offsets added to past commands on half the training examples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, help="a new directory for the run")
    args = parser.parse_args()
    if min(args.epochs, args.save_interval, args.batch_size) < 1:
        parser.error("epochs, save-interval and batch-size must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.history_noise_rad) or args.history_noise_rad < 0:
        parser.error("lr must be finite and positive, and history-noise-rad finite and nonnegative")
    return args


@torch.no_grad()
def action_metrics(actor, data, geometry):
    rest, lower, upper = geometry
    raw = actor(data.history)
    decoded, target = decode_getup(raw, data.previous_target, rest, lower, upper, DT)
    predicted = target - data.previous_target
    expected = rest + .25 * data.action[:, :12] - data.previous_target
    moving = expected.abs() > .01
    return {
        "leg_mae_rad": float((target - (rest + .25 * data.action[:, :12])).abs().mean()),
        "active_direction_fraction": float(((predicted * expected)[moving] > 0).float().mean()) if moving.any() else None,
        "leg_slew_limit_fraction": float((predicted.abs() >= TARGET_SLEW * DT - 1e-4).float().mean()),
        "wheel_mae_rad_s": float(20. * (decoded[:, 12:] - data.action[:, 12:]).abs().mean()),
    }


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    manifest = args.references.resolve()
    reference_data = load_references(manifest)
    base = args.base or ROOT / json.loads(manifest.read_text())["standing_checkpoint"]
    original = torch.load(base, weights_only=True, map_location="cpu")
    if policy_format(original) != STANDING_FORMAT:
        raise ValueError(f"expected a robot standing checkpoint in {base}")
    standing = {key: original[key] for key in ("format", "actor", "actor_hidden", "dt", "history",
                                               "step", "actor_wheel_vel", "env_action_order")}
    load_controller(standing)  # Validate observation and action conventions before writing a run.
    geometry = leg_geometry()
    samples = [clip_examples(clip, *geometry) for clip in reference_data]
    data = Examples(*(torch.cat(values).to(args.device) for values in zip(*samples)))
    geometry = tuple(t.to(args.device) for t in geometry)
    clips = [{"side": clip["side"], "kind": clip["kind"], "intervals": len(sample.action)}
             for clip, sample in zip(reference_data, samples)]

    actor = make_reference_actor().to(args.device)
    # All four wheel labels in the current demonstrations are zero. This initial
    # condition reproduces them even off the reference path; nonzero labels train normally.
    with torch.no_grad():
        actor[-1].weight[12:].zero_()
        actor[-1].bias[12:].zero_()
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .01)
    run = args.output or ROOT / "runs" / ("getup_bc_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(exist_ok=False, parents=True)
    training = {
        "references": str(manifest), "reference_sha256": reference_digest(manifest),
        "base": str(base.resolve()), "base_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
        "clips": clips, "examples": len(data.action), "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "history_noise_rad": args.history_noise_rad, "save_interval": args.save_interval,
        "device": args.device, "standing_step": standing["step"],
    }
    (run / "run.json").write_text(json.dumps(training, indent=2, allow_nan=False) + "\n")
    print(f"{len(data.action)} expert intervals across {len(clips)} clips. Run directory = {run.resolve()}",
          flush=True)
    with (run / "metrics.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            for indices in torch.randperm(len(data.action), device=args.device).split(args.batch_size):
                history = perturb_previous_commands(data.history[indices], data.driven_history[indices],
                                                    args.history_noise_rad)
                loss = imitation_loss(actor(history), data.raw_target[indices], data.leg_scale[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            lr_used = schedule.get_last_lr()[0]
            schedule.step()
            save = epoch % args.save_interval == 0 or epoch == args.epochs
            if epoch != 1 and epoch % 100 and not save:
                continue
            # These are single-step metrics on teacher histories. The separate
            # autonomous rollout evaluates compounding errors and actual recovery.
            metrics = {"epoch": epoch, "lr": lr_used, **action_metrics(actor, data, geometry)}
            line = json.dumps(metrics, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)
            if save:
                checkpoint = run / f"bc_{epoch:05d}.pt"
                weights = {name: param.cpu() for name, param in actor.state_dict().items()}
                torch.save(dict(format=BC_FORMAT, completed=epoch, training=training, standing=standing,
                                actor=weights, teacher_forced_metrics=metrics), checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
                print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    train(arguments())
