"""Fine-tune a get-up actor on expert clips and labeled MuJoCo rollout histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "references/go2w-supermimic")]
from recovery_training.checkpoint import policy_format
from recovery_training.getup_bc import Examples, clip_examples, imitation_loss, leg_geometry
from recovery_training.getup_reference_policy import BC_FORMAT, load_reference_actors
from recovery_training.getup_references import load_references, reference_digest
from scripts.train_getup_bc import action_metrics


SIDES = ("left", "right", "back")
# Each update draws 24 rows from each of six pools: clean/rollout x left/right/back.
ROWS_PER_POOL = 24
UPDATES_PER_EPOCH = 4


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/getup_bc_10k_s42/bc_02000.pt")
    parser.add_argument("--references", type=Path, default=ROOT / "runs/getup_b_references_20261126/manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="new training directory")
    parser.add_argument("--epochs", type=int, default=10000, help="additional epochs; each samples 576 labeled actions")
    parser.add_argument("--collect-interval", type=int, default=500, help="epochs between fresh MuJoCo collections")
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-5, help="initial Adam learning rate, cosine-decayed to 10%%")
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if min(args.epochs, args.collect_interval, args.save_interval) < 1:
        parser.error("epochs, collect-interval and save-interval must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        parser.error("lr must be finite and positive, and seed nonnegative")
    return args


def combine(groups):
    return Examples(*(torch.cat(parts) for parts in zip(*groups)))


def batch_indices(sizes):
    # Sample each pool separately so long clips or heavily represented poses
    # cannot drown out a shorter one. Pools are contiguous in the combined table.
    offsets = sizes.cumsum(0) - sizes
    draws = torch.rand(UPDATES_PER_EPOCH, len(sizes), ROWS_PER_POOL)
    return ((draws * sizes[:, None]).long() + offsets[:, None]).flatten(1)


def load_inputs(checkpoint, manifest):
    parent = torch.load(checkpoint, weights_only=True, map_location="cpu")
    digest = reference_digest(manifest)
    if policy_format(parent) != BC_FORMAT:
        raise ValueError("Expected a get-up behavior-cloning checkpoint")
    actor, _ = load_reference_actors(parent)
    standing = parent["standing"]
    base_path = ROOT / json.loads(manifest.read_text())["standing_checkpoint"]
    audited = torch.load(base_path, weights_only=True, map_location="cpu")
    if (audited["actor"].keys() != standing["actor"].keys()
            or any(not torch.equal(t, standing["actor"][k]) for k, t in audited["actor"].items())
            or any(audited[k] != standing[k] for k in ("format", "actor_hidden", "dt", "history", "step",
                                                         "actor_wheel_vel", "env_action_order"))):
        raise ValueError("Embedded standing controller differs from the audited reference controller")
    geometry = leg_geometry()
    clean = {}
    for clip in load_references(manifest):
        if clip["kind"] == "full":
            side = clip["side"]
            if side in clean:
                raise ValueError(f"Multiple full clips for {side}")
            clean[side] = clip_examples(clip, *geometry)
    if set(clean) != set(SIDES):
        raise ValueError("One full left, right and back demonstration is required")
    provenance = dict(parent_checkpoint=str(checkpoint), parent_completed=parent["completed"],
                      parent_reference_sha256=parent.get("training", {}).get("reference_sha256"),
                      parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      references=str(manifest), reference_sha256=digest, base=str(base_path.resolve()),
                      base_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(), standing_step=standing["step"])
    return actor, standing, geometry, clean, provenance


def train(args):
    from recovery_training.getup_bc_rollouts import RolloutCollector

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    checkpoint, manifest = args.checkpoint.resolve(), args.references.resolve()
    actor, standing, geometry, clean, provenance = load_inputs(checkpoint, manifest)
    collector = RolloutCollector(checkpoint, manifest)
    rounds = math.ceil(args.epochs / args.collect_interval)
    training = dict(**provenance, method="dataset aggregation", epochs=args.epochs, seed=args.seed, lr=args.lr,
                    collect_interval=args.collect_interval, save_interval=args.save_interval,
                    rounds=rounds, initial_teacher_fraction=.75, final_teacher_fraction=0. if rounds > 1 else .75,
                    device="cpu", rows_per_source_and_pose=ROWS_PER_POOL, updates_per_epoch=UPDATES_PER_EPOCH,
                    clean_rows={side: len(data.action) for side, data in clean.items()})
    run = args.output
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(checkpoint, run / "baseline.pt")
    (run / "run.json").write_text(json.dumps(training, indent=2, allow_nan=False) + "\n")
    print(f"Starting at {checkpoint.name}, {rounds} collections in {run.resolve()}", flush=True)

    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .1)
    expert = combine([clean[side] for side in SIDES])
    aggregate = {}
    with (run / "collections.jsonl").open("w") as collections, (run / "metrics.jsonl").open("w") as metrics:
        for epoch in range(1, args.epochs + 1):
            if (epoch - 1) % args.collect_interval == 0:
                round_index = (epoch - 1) // args.collect_interval
                teacher_fraction = .75 * (1 - round_index / max(1, rounds - 1))
                actor.eval()
                fresh, stats = collector.collect(actor, teacher_fraction, rng)
                actor.train()
                for side in SIDES:
                    if side not in fresh or len(fresh[side].action) == 0:
                        raise RuntimeError(f"Round {round_index + 1} produced no usable {side} rollout labels")
                    aggregate[side] = (combine([aggregate[side], fresh[side]]) if side in aggregate else fresh[side])
                latest = combine([fresh[side] for side in SIDES])
                pools = [source[side] for source in (clean, aggregate) for side in SIDES]
                pool_sizes = torch.tensor([len(pool.action) for pool in pools])
                table = combine(pools)
                summary = dict(round=round_index + 1, before_epoch=epoch, teacher_fraction=teacher_fraction,
                               added={side: len(fresh[side].action) for side in SIDES},
                               accumulated={side: len(aggregate[side].action) for side in SIDES})
                print(json.dumps(summary, allow_nan=False), flush=True)
                print(json.dumps(dict(**summary, rollouts=stats), allow_nan=False), file=collections, flush=True)

            for idx in batch_indices(pool_sizes):
                loss = imitation_loss(actor(table.history[idx]), table.raw_target[idx], table.leg_scale[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            lr = schedule.get_last_lr()[0]
            schedule.step()
            save = epoch % args.save_interval == 0 or epoch == args.epochs
            if epoch == 1 or epoch % 100 == 0 or save:
                row = dict(epoch=epoch, lr=lr, expert=action_metrics(actor, expert, geometry),
                           latest_rollout=action_metrics(actor, latest, geometry))
                line = json.dumps(row, allow_nan=False)
                print(line, flush=True)
                print(line, file=metrics, flush=True)
            if save:
                path = run / f"bc_{epoch:05d}.pt"
                torch.save(dict(format=BC_FORMAT, completed=epoch, training=training, standing=standing,
                                actor=actor.state_dict(), teacher_forced_metrics=row["expert"]),
                           path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    train(arguments())
