"""Physical contract stored with each robot standing actor."""
from dataclasses import dataclass, fields
import math

import torch


@dataclass(frozen=True)
class StandingConfig:
    high_impulse: bool = False
    leg_action_scale_rad: tuple[float, float, float] = (.25, .25, .25)  # hip, thigh, calf
    wheel_action_scale_rad_s: float = 20.
    max_tilt_deg: float = 60.
    min_height_m: float = .25
    leg_soft_margin_deg: float = 0.
    leg_kp: float = 100.
    leg_kd: float = 2.
    wheel_kd: float = 1.

    @classmethod
    def from_config(cls, config):
        defaults = cls()
        if config.get("high_impulse"):
            defaults = cls(high_impulse=True, leg_action_scale_rad=(.38, .32, .38),
                           wheel_action_scale_rad_s=65., leg_soft_margin_deg=5.)
        values = {f.name: config[f.name] for f in fields(cls) if config.get(f.name) is not None}
        scales = values.get("leg_action_scale_rad", defaults.leg_action_scale_rad)
        scales = (scales,) if isinstance(scales, (int, float)) else tuple(scales)
        hip, thigh, calf = scales * 3 if len(scales) == 1 else scales
        return cls(**{**vars(defaults), **values, "leg_action_scale_rad": (hip, thigh, calf)})

    @property
    def upright_limit(self):
        return math.cos(math.radians(self.max_tilt_deg))

    def scales(self, tensor):
        return tensor.new_tensor(self.leg_action_scale_rad * 4 + (self.wheel_action_scale_rad_s,) * 4)

    def settled_wheels(self, loads):
        return loads > 50. if self.high_impulse else loads >= 10.

    def action_bounds(self, rest, joint_limits):
        margin = math.radians(self.leg_soft_margin_deg)
        scales = self.scales(rest)[:12]
        return ((joint_limits[..., 0] + margin - rest) / scales,
                (joint_limits[..., 1] - margin - rest) / scales)


def clip_standing_action(action, bounds):
    if bounds is None:
        return action
    return torch.cat((action[..., :12].clamp(*bounds), action[..., 12:]), -1)


def apply_standing_impedance(physical, previous_legs, state, planar_speed, loads, leg_bounds,
                             wheel_offset, wheel_hold, leg_impedance):
    """Apply the standing control law in rad and rad/s, in canonical FL/FR/RL/RR order."""
    legs, wheels = physical[:, :12], physical[:, 12:]
    if leg_impedance is not None:
        support = (loads / 30.).clamp(0, 1).repeat_interleave(3, dim=1)
        motion = (planar_speed / .8 + .20 * state[:, 7:9].norm(dim=1)).clamp_max(1.)[:, None]
        yield_offset = leg_impedance["yield_fraction"] * support * (state[:, 10:22] - legs)
        damping = leg_impedance["swing_damping_s"] * (1. - support) * state[:, 22:34]
        target = legs + (motion * (yield_offset - damping)).clamp(-.25, .25)
        limit = leg_impedance["swing_step_rad"] + support * leg_impedance["loaded_extra_step_rad"]
        legs = (previous_legs + (target - previous_legs).clamp(-limit, limit)).clamp(*leg_bounds)
    if wheel_hold is not None:
        tilt_motion = state[:, 1:3].norm(dim=1) + .10 * state[:, 7:9].norm(dim=1)
        brake = wheel_hold["weight"] * (1. - ((tilt_motion - wheel_hold["release_onset"]) / .5).clamp(0, 1))
        wheels = torch.lerp(wheels, wheel_hold["angle_gain"] * wheel_offset, brake[:, None])
    return torch.cat((legs, wheels), dim=1)
