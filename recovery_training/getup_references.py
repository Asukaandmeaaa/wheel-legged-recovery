"""Read versioned 50 Hz robot reference clips shared by MuJoCo and Isaac."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .joints import ROBOT_LEG_JOINT_NAMES, ROBOT_WHEEL_JOINT_NAMES


JOINT_NAMES = ROBOT_LEG_JOINT_NAMES + ROBOT_WHEEL_JOINT_NAMES


def _entries(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1 or not math.isclose(manifest["dt"], .02, abs_tol=1e-7):
        raise ValueError(f"Expected version 1 robot references at 50 Hz in {path}")
    if not manifest.get("clips"):
        raise ValueError(f"No accepted reference clips in {path}")
    names = [entry["file"] for entry in manifest["clips"]]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate reference clip filenames in {path}")
    for entry in manifest["clips"]:
        file = path.parent / entry["file"]
        if file.suffix != ".npz" or not file.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError(f"Invalid reference clip path {file}")
        yield entry, file


def reference_digest(path):
    """Pin the manifest and exact state/action data across training resumes."""
    digest = hashlib.sha256(Path(path).read_bytes())
    for _, file in _entries(path):
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def load_references(path):
    """Return aligned pre-action states, with outgoing commands on frames 0..T-2."""
    clips = []
    for entry, file in _entries(path):
        with np.load(file, allow_pickle=False) as archive:
            side, kind = entry["side"], entry["kind"]
            frames = entry["frames"]
            if side not in ("left", "right", "back") or kind not in ("full", "partial"):
                raise ValueError(f"Invalid starting side or clip type in {file}")
            if frames < 2 or (str(archive["side"].item()), str(archive["kind"].item())) != (side, kind):
                raise ValueError(f"Manifest does not match reference metadata in {file}")
            if archive["joint_names"].tolist() != JOINT_NAMES or not math.isclose(
                    float(archive["dt"].item()), .02, abs_tol=1e-7):
                raise ValueError(f"Wrong joint order or sample time in {file}")
            clip = {"side": side, "kind": kind}
            for field, width in (("root_state", 13), ("joint_pos", 16), ("joint_vel", 16), ("action", 16)):
                array = archive[field].astype(np.float32, copy=False)
                if array.shape != (frames, width) or not np.isfinite(array).all():
                    raise ValueError(f"Expected {frames} finite {width}-D samples of {field} in {file}")
                clip[field] = array
            if not np.allclose(np.linalg.norm(clip["root_state"][:, 3:7], axis=1), 1., atol=2e-4):
                raise ValueError(f"Expected unit wxyz quaternions in {file}")
            clips.append(clip)
    return clips
