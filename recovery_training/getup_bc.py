"""Supervised examples for the portable robot get-up actor, in its live action convention."""
import re
from typing import NamedTuple
import xml.etree.ElementTree as ET

import torch
from torch.nn import functional as F

from go2w_supermimic.core.policy import FRAME_DIM, TERMS, frame, push_history
from .getup_policy import HISTORY, TO_ENV
from .getup_reference_policy import ANGLE_MARGIN, decode_getup
from .hardware import ASSET_DIR
from .joints import ROBOT_DEFAULT_JOINT_POS, ROBOT_LEG_JOINT_NAMES


DT = .02
ACTION_START = sum(TERMS[:4]) * HISTORY
ACTION_END = ACTION_START + 16 * HISTORY


class Examples(NamedTuple):
    history: torch.Tensor
    previous_target: torch.Tensor
    action: torch.Tensor
    raw_target: torch.Tensor
    leg_scale: torch.Tensor
    driven_history: torch.Tensor


def leg_geometry():
    urdf = ASSET_DIR / "urdf/robot.urdf"
    limits = {joint.get("name"): joint.find("limit") for joint in ET.parse(urdf).findall("joint")}
    lower = torch.tensor([float(limits[name].get("lower")) for name in ROBOT_LEG_JOINT_NAMES]) + ANGLE_MARGIN
    upper = torch.tensor([float(limits[name].get("upper")) for name in ROBOT_LEG_JOINT_NAMES]) - ANGLE_MARGIN
    rest = torch.tensor([next(value for pattern, value in ROBOT_DEFAULT_JOINT_POS.items()
                              if re.fullmatch(pattern, name)) for name in ROBOT_LEG_JOINT_NAMES])
    return rest, lower, upper


def in_body(quaternion, world):
    # Inverse rotation by a unit wxyz quaternion.
    xyz = quaternion[:, 1:]
    cross = 2 * torch.linalg.cross(xyz, world)
    return world - quaternion[:, :1] * cross + torch.linalg.cross(xyz, cross)


def clip_examples(clip, rest, lower, upper):
    # The last archived state has no outgoing command. Never shift actions forward.
    root, joints, velocity, action = (torch.as_tensor(clip[key][:-1]) for key in
                                      ("root_state", "joint_pos", "joint_vel", "action"))
    count = len(root)
    state = torch.zeros(count, 38)
    gravity = torch.zeros(count, 3)
    gravity[:, 2] = -1.
    state[:, 1:4] = in_body(root[:, 3:7], gravity)
    state[:, 7:10] = in_body(root[:, 3:7], root[:, 10:13])
    state[:, 10:22] = joints[:, :12] - rest
    state[:, 22:34] = velocity[:, :12]
    previous_action = torch.zeros_like(action)
    previous_action[1:] = action[:-1, TO_ENV]
    frames = frame(state, previous_action, torch.zeros(count, 3), torch.zeros(count, 12))
    # The viewer fills the history with the settled, measured pose and zero actuation.
    past = torch.zeros(1, HISTORY * FRAME_DIM)
    for _ in range(HISTORY - 1):
        past = push_history(past, frames[:1], HISTORY)
    observations = []
    for latest in frames.split(1):
        past = push_history(past, latest, HISTORY)
        observations.append(past)

    target = rest + .25 * action[:, :12]
    previous_target = torch.cat((joints[:1, :12], target[:-1]), dim=0)
    span = torch.where(target >= rest, upper - rest, rest - lower)
    bounded = torch.cat(((target - rest) / span, action[:, 12:]), dim=-1)
    if bounded.abs().max() > 1. + 1e-6:
        raise ValueError(f"{clip['side']} reference contains out-of-range commands")
    raw_target = bounded.clamp(-.999999, .999999).atanh()
    decoded, _ = decode_getup(raw_target, previous_target, rest, lower, upper, DT)
    if not torch.allclose(decoded, action, atol=3e-5, rtol=0):
        raise ValueError(f"{clip['side']} reference contains commands unreachable by the live decoder")
    # Local d(target radians)/d(raw) balances leg channels when fitting inverse-tanh labels.
    leg_scale = span * (1. - bounded[:, :12].square()).clamp_min(.05)
    driven_history = torch.arange(count)[:, None] + torch.arange(1 - HISTORY, 1) > 0
    return Examples(torch.cat(observations), previous_target, action, raw_target, leg_scale, driven_history)


def perturb_previous_commands(history, driven_history, std_rad):
    """Slightly bias the observed past targets on half the rows to discourage copying them."""
    if std_rad == 0.:
        return history
    noisy = history.clone()
    offsets = torch.zeros((len(noisy), 16), device=noisy.device)
    offsets[:, :12] = torch.randn_like(offsets[:, :12]) * (4. * std_rad)
    offsets *= torch.rand_like(offsets[:, :1]) < .5
    # The same joint offset is applied across the driven part of a history. The
    # five passive reset frames and the wheel/command channels stay exact.
    actions = noisy[:, ACTION_START:ACTION_END].reshape(-1, HISTORY, 16)
    actions.add_(offsets[:, None, TO_ENV] * driven_history[:, :, None])
    return noisy


def imitation_loss(raw, target, leg_scale):
    # Fit the pre-tanh output. Backpropagating only through the rate limiter would
    # give a zero gradient when the desired target is over one step away.
    leg_error = (raw[:, :12] - target[:, :12]) * leg_scale
    legs = F.smooth_l1_loss(leg_error, torch.zeros_like(leg_error), beta=.05)
    wheels = F.smooth_l1_loss(raw[:, 12:], target[:, 12:], beta=.05)
    return legs + wheels
