"""Compatibility entry point for the blind MuJoCo recovery trials."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.mujoco_standing import mj


def record(test, row, wrench):
    """Read a post-integration row in the established reference audit format."""
    d = test.data
    row[:7] = d.qpos[:7]
    row[7:10] = d.qvel[:3]
    mj.mju_rotVecQuat(row[10:13], d.qvel[3:6], d.qpos[3:7])
    row[13:29] = d.qpos[test.qpos]
    row[29:45] = d.qvel[test.dofs]
    row[45:57] = d.qfrc_applied[test.dofs[:12]]
    row[57] = 0.
    # Same aggregate normal-force criterion as the MuJoCo reference search.
    for j, contact in enumerate(d.contact):
        if test.floor in contact.geom and contact.dist <= 0.:
            mj.mj_contactForce(test.model, d, j, wrench)
            row[57] += max(0., wrench[0])
    row[58:62] = test.standing_loads


def main():
    """Compare legacy BC checkpoints from fresh random physical releases."""
    import argparse
    import json
    import shutil
    import subprocess

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new evaluation directory")
    parser.add_argument("--seed", type=int, default=492113)
    parser.add_argument("--drops", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=18.)
    args = parser.parse_args()
    candidates = sorted(args.checkpoint.glob("bc_*.pt")) if args.checkpoint.is_dir() else [args.checkpoint]
    if not candidates or args.drops <= 0:
        parser.error("provide a checkpoint and a positive number of random drops")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(seed=args.seed, checkpoints={}, selected=None)
    best = None
    for path in candidates:
        output = args.output / (path.stem + ".json")
        subprocess.run([sys.executable,str(ROOT/"scripts/evaluate_recovery_mujoco.py"),
                        "--checkpoint",str(path),"--forces","--drops",str(args.drops),
                        "--seconds",str(args.seconds),"--followup","--seed",str(args.seed),"--output",str(output)],
                       check=True)
        row = json.loads(output.read_text())["summary"]["drop"]
        report["checkpoints"][str(path.resolve())] = row
        score = (row["safe_handoff_stable"],row["final_stable"])
        if score[0] and (best is None or score > best[0]):
            best = (score,path)
    if best:
        shutil.copyfile(best[1],args.output/"best.pt")
        report["selected"] = str(best[1].resolve())
    (args.output/"result.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
