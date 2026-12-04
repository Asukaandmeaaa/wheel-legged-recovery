"""Portable Route B get-up actor and the frozen standing actor stored alongside it."""
import math
import torch
from torch import nn

from go2w_supermimic.core.policy import FRAME_DIM
from .checkpoint import policy_format
from .getup_policy import HISTORY, STANDING_FORMAT, load_controller


FORMAT = "reference-getup-ppo-v1"
BC_FORMAT = "reference-getup-bc-v1"
HIDDEN = (192, 128)
ANGLE_MARGIN = math.radians(5.)
TARGET_SLEW = 6.  # rad/s


def decode_getup(raw, previous_target, rest, lower, upper, dt):
    """Return the canonical command and the new absolute target for the leg slew limiter."""
    bounded = raw.tanh()
    span = torch.where(bounded[..., :12] >= 0, upper - rest, rest - lower)
    desired = rest + bounded[..., :12] * span
    step = TARGET_SLEW * dt
    target = (previous_target + (desired - previous_target).clamp(-step, step)).clamp(lower, upper)
    return torch.cat(((target - rest) * 4., bounded[..., 12:]), -1), target


def make_reference_actor():
    return nn.Sequential(nn.Linear(FRAME_DIM * HISTORY, HIDDEN[0]), nn.ELU(),
                         nn.Linear(*HIDDEN), nn.ELU(), nn.Linear(HIDDEN[-1], 16))


def standing_payload(checkpoint, path=None):
    """Resolve and validate a deployable standing actor without copying its training state."""
    source = (torch.load(path, map_location="cpu", weights_only=True)
              if path is not None else checkpoint["standing"])
    if policy_format(source) != STANDING_FORMAT:
        raise ValueError("expected a robot standing checkpoint")
    fields = ("format", "actor", "actor_hidden", "dt", "history", "step", "actor_wheel_vel", "env_action_order")
    return {**{key: source[key] for key in fields}, "config": source.get("config", {})}


def load_reference_actors(checkpoint, standing_path=None):
    """Return (raw get-up actor, frozen standing actor) for either training method."""
    fmt = policy_format(checkpoint)
    if fmt not in (FORMAT, BC_FORMAT) or policy_format(checkpoint.get("standing", {})) != STANDING_FORMAT:
        raise ValueError("expected a Route B get-up checkpoint with a standing actor")
    actor = make_reference_actor()
    if fmt == BC_FORMAT:
        weights = checkpoint["actor"]
    else:
        weights = {k.removeprefix("actor."): v for k, v in checkpoint["ppo"].items() if k.startswith("actor.")}
    actor.load_state_dict(weights)
    standing = standing_payload(checkpoint, standing_path)
    base = load_controller(standing).requires_grad_(False)
    if standing_path is None:
        base.wheel_hold = checkpoint.get("wheel_hold", base.wheel_hold)
        base.leg_impedance = checkpoint.get("leg_impedance", base.leg_impedance)
    base.standing_step = standing["step"]
    return actor.eval(), base
