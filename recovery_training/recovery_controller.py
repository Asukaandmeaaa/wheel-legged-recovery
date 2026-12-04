"""The 50 Hz robot recovery controller, shared by PhysX and MuJoCo."""
import math
from enum import IntEnum

import torch

from go2w_supermimic.core.policy import FRAME_DIM, frame, push_history
from .standing_config import StandingConfig, apply_standing_impedance, clip_standing_action
from .standing_actor import history_action_slice, history_action_units
from .getup_policy import HISTORY, TO_ENV
from .getup_reference_policy import ANGLE_MARGIN, decode_getup


class Phase(IntEnum):
    STANDING = 0
    FALL_DAMPING = 1
    GETUP = 2
    HANDOFF = 3
    PROTECT = 4


DT = .02
LEG_KP, LEG_KD, WHEEL_KD = 100., 2., 1.
DAMP_KP, DAMP_KD = 15., 4.5
IMPACT_HOLD_S, IMPACT_RELEASE_S = .12, .20
LOAD_N = 10.
BLEND_TICKS = math.ceil(.15 / DT)
SOFT_GRACE_S, SPEED_LIMIT, TORQUE_LIMIT, AIR_LIMIT_S = .2, 12., 120., .04


SAFETY_NAMES = ("hard_limit", "soft_margin", "speed", "torque", "airborne")


def safety_violations(phase, age_s, margin, speed, torque, air_s):
    """Per-substep physical limits. All inputs have one scalar per sample."""
    active = (phase == Phase.GETUP) | (phase == Phase.HANDOFF)
    strict = (phase == Phase.HANDOFF) | (age_s > SOFT_GRACE_S + 1e-6)
    flags = torch.stack((margin < -1e-5, strict & (margin < ANGLE_MARGIN - 1e-5),
                         speed > SPEED_LIMIT, torque > TORQUE_LIMIT, air_s > AIR_LIMIT_S + 1e-6), dim=1)
    return active[:, None] & flags


def steady(state, planar_speed, loads, config=StandingConfig()):
    return ((-state[:, 3] > math.cos(math.radians(15))) & (state[:, 0] > .33)
            & (state[:, 7:10].norm(dim=1) < .5) & (planar_speed < .2)
            & config.settled_wheels(loads).all(1))


class RecoveryController:
    """Inputs and commands are canonical FL/FR/RL/RR legs followed by wheels.

    past ends one frame before the current observation. Only command() commits
    a frame. Looking at an observation multiple times never advances history.
    age counts control intervals actually commanded in the current phase.
    """
    def __init__(self, rest, bounds, standing_config=StandingConfig(), wheel_hold=None, leg_impedance=None,
                 *, early_protection=False):
        self.rest = rest
        self.early_protection = early_protection
        self.getup_scale = StandingConfig().scales(rest)
        self.set_standing_config(standing_config, bounds, wheel_hold, leg_impedance)
        self.lower, self.upper = bounds[..., 0] + ANGLE_MARGIN, bounds[..., 1] - ANGLE_MARGIN
        self.target = rest.clone()
        n = rest.shape[0]
        self.phase = torch.zeros(n, device=rest.device, dtype=torch.long)
        self.streak = torch.zeros_like(self.phase)
        self.age = torch.zeros_like(self.phase)
        self.retry = torch.zeros_like(self.phase, dtype=torch.bool)
        self.past = rest.new_zeros(n, HISTORY * FRAME_DIM)
        self.action = rest.new_zeros(n, 16)
        self.blend_from = torch.zeros_like(self.action)
        self.command_zero = rest.new_zeros(n, 3)
        self.bias_zero = torch.zeros_like(rest)

    def set_standing_config(self, config, bounds, wheel_hold=None, leg_impedance=None):
        self.standing_config = config
        self.wheel_hold = wheel_hold
        self.leg_impedance = leg_impedance
        self.wheel_anchor = self.rest.new_zeros(self.rest.shape[0], 4)
        self.wheel_anchored = torch.zeros_like(self.wheel_anchor[:, 0], dtype=torch.bool)
        self.standing_scale = config.scales(self.rest)
        self.standing_bounds = (config.action_bounds(self.rest, bounds) if config.leg_soft_margin_deg else None)
        margin = math.radians(config.leg_soft_margin_deg)
        self.leg_offset_min = bounds[..., 0] + margin - self.rest
        self.leg_offset_max = bounds[..., 1] - margin - self.rest
        self.standing_to_getup = self.standing_scale / self.getup_scale
        self.history_units = history_action_units(self.getup_scale / self.standing_scale, TO_ENV, HISTORY)
        self.same_units = torch.equal(self.standing_scale, self.getup_scale)
        self.tip_upright = math.cos(math.radians(min(60., config.max_tilt_deg)))
        self.low_upright = math.cos(math.radians(48.))
        self.low_height = .25

    def standing_observation(self, getup_history):
        if self.same_units:
            return getup_history
        history = getup_history.clone()
        history[:, history_action_slice(HISTORY)] *= self.history_units
        return history

    @torch.inference_mode()
    def reset(self, ids=slice(None)):
        self.phase[ids] = Phase.STANDING
        self.age[ids] = self.streak[ids] = 0
        self.retry[ids] = False
        self.wheel_anchored[ids] = False
        self.past[ids] = self.action[ids] = self.blend_from[ids] = 0
        self.target[ids] = self.rest[ids]

    def observation(self, state):
        latest = frame(state, self.action[:, TO_ENV], self.command_zero, self.bias_zero)
        return push_history(self.past, latest, HISTORY)

    def _lateral_risk(self, state, loads):
        roll = torch.atan2(-state[:, 2], -state[:, 3])
        outward_rate = state[:, 7] * roll.sign()
        left, right = loads[:, ::2].sum(1), loads[:, 1::2].sum(1)
        unloading = torch.minimum(left, right) < .15 * (left + right).clamp_min(2 * LOAD_N)
        # Predict 80 ms ahead only while rolling outward and losing support.
        return (unloading & (roll.abs() > math.radians(25)) & (outward_rate > 1.2)
                & (roll.abs() + .08 * outward_rate > math.radians(52)))

    def command(self, state, planar_speed, loads, history, standing, raw, wheel_position=None):
        old = self.phase
        upright, z = -state[:, 3], state[:, 0]
        omega = state[:, 7:10].norm(dim=1)
        supported = loads.amin(1) >= LOAD_N
        fall = ((upright < self.tip_upright) |
                ((upright < self.low_upright) & (z < self.low_height)))
        settled = (omega < .8) & (planar_speed < .4) & (z < .35)
        upright_loaded = (upright > math.cos(math.radians(18))) & (z > .36) & supported
        near = upright_loaded & (omega < .8) & (state[:, 10:22].abs().amax(1) < .65)
        standing_now, damping = old == Phase.STANDING, old == Phase.FALL_DAMPING
        getup, handoff = old == Phase.GETUP, old == Phase.HANDOFF
        qualifies = (damping & settled) | (getup & near)
        protecting = old == Phase.PROTECT
        if self.early_protection:
            balanced = ((upright > math.cos(math.radians(24))) & (omega < 1.2)
                        & (loads[:, ::2].amax(1) >= LOAD_N) & (loads[:, 1::2].amax(1) >= LOAD_N))
            qualifies |= (standing_now & self._lateral_risk(state, loads)) | (protecting & balanced)
        streak = torch.where(qualifies, self.streak + 1, 0)
        abort = handoff & ((upright < math.cos(math.radians(55))) | (z < .25))
        transfer = (getup & (streak >= BLEND_TICKS)) | (damping & upright_loaded & ~self.retry)
        if self.early_protection:
            # A robot perched on two contacts must not remain in protection indefinitely.
            expired = protecting & (self.age >= round(.50 / DT))
            transfer |= protecting & (streak >= 3)
            transfer |= expired & (upright > math.cos(math.radians(40))) & (z > self.low_height)
            fall |= expired & ~transfer
        retry = getup & (self.age >= round(6. / DT)) & ~transfer
        enter_getup = damping & ~transfer & torch.where(
            self.retry, self.age >= round(.4 / DT), (streak >= 8) | (self.age >= round(1. / DT)))
        next_phase = torch.where(handoff & (self.age >= BLEND_TICKS), int(Phase.STANDING), old)
        if self.early_protection:
            next_phase = torch.where(standing_now & (streak >= 2), int(Phase.PROTECT), next_phase)
        next_phase = torch.where(transfer, int(Phase.HANDOFF), next_phase)
        next_phase = torch.where(enter_getup, int(Phase.GETUP), next_phase)
        next_phase = torch.where(((standing_now | protecting) & fall) | retry | abort,
                                 int(Phase.FALL_DAMPING), next_phase)
        changed = old != next_phase
        self.phase = next_phase
        self.retry = torch.where(changed, retry, self.retry)
        self.age = torch.where(changed, 1, self.age + 1)
        self.streak = torch.where(changed, 0, streak)
        q = (self.rest + state[:, 10:22]).clamp(self.lower, self.upper)
        target = torch.where(enter_getup[:, None], q, self.target)
        getup_action, target = decode_getup(raw, target, self.rest, self.lower, self.upper, DT)
        self.target = torch.where((next_phase == Phase.GETUP)[:, None], target, self.target)
        standing = clip_standing_action(standing, self.standing_bounds)
        standing_physical = standing * self.standing_scale
        standing_action = standing * self.standing_to_getup
        if self.leg_impedance is not None or self.wheel_hold is not None:
            parked = next_phase == Phase.STANDING
            offset = None
            if self.wheel_hold is not None:
                if wheel_position is None:
                    raise ValueError("wheel encoder positions are required by this standing controller")
                margin = self.wheel_hold["angle_window_rad"]
                offset = torch.where((self.wheel_anchored & parked)[:, None],
                                     (self.wheel_anchor - wheel_position).clamp(-margin, margin), 0.)
                self.wheel_anchor = wheel_position + offset
                self.wheel_anchored = parked
            filtered = apply_standing_impedance(
                standing_physical, self.action[:, :12] * self.getup_scale[:12], state, planar_speed, loads,
                (self.leg_offset_min, self.leg_offset_max), offset, self.wheel_hold, self.leg_impedance)
            standing_physical = torch.where(parked[:, None], filtered, standing_physical)
            standing_action = torch.where(parked[:, None], filtered / self.getup_scale, standing_action)
        self.blend_from = torch.where(transfer[:, None], self.action * self.getup_scale, self.blend_from)
        weight = (self.age.float() / BLEND_TICKS).clamp_max(1.)[:, None]
        blend = torch.lerp(self.blend_from, standing_physical, weight)
        is_handoff = (next_phase == Phase.HANDOFF)[:, None]
        is_getup = (next_phase == Phase.GETUP)[:, None]
        is_damping = (next_phase == Phase.FALL_DAMPING)[:, None]
        physical = torch.where(is_handoff, blend, standing_physical)
        # Retain the get-up actor's original observation units and exact decoder
        # outputs. A wide standing command can legitimately exceed one in these units.
        action = torch.where(is_handoff, blend / self.getup_scale, standing_action)
        physical = torch.where(is_getup, getup_action * self.getup_scale, physical)
        self.action = torch.where(is_damping, 0., torch.where(is_getup, getup_action, action))
        self.past = history
        physical = torch.where(is_damping, 0., physical)
        if self.early_protection:
            protect = (next_phase == Phase.PROTECT)[:, None]
            measured = state[:, 10:22]
            support = (loads / 40.).clamp(0., 1.).repeat_interleave(3, dim=1)
            # Loaded legs keep the original 78K support command. Unloaded
            # legs follow the measured pose, producing little spring torque.
            protected = torch.lerp(measured, standing_physical[:, :12], support)
            # During initial ground impact take the spring bias off the legs.
            # Restore the original damping posture before the usual get-up.
            remaining = IMPACT_HOLD_S + IMPACT_RELEASE_S - (self.age - 1) * DT
            release = (remaining / IMPACT_RELEASE_S).clamp(0., 1.)[:, None]
            damping_legs = release * (1. - support) * measured
            legs = torch.where(protect, protected, torch.where(is_damping, damping_legs, physical[:, :12]))
            legs = torch.where(protect | is_damping, legs.clamp(self.leg_offset_min, self.leg_offset_max), legs)
            physical = torch.cat((legs, physical[:, 12:]), dim=1)
            self.action = torch.where(protect | is_damping, physical / self.getup_scale, self.action)
        return physical

    def motor_gains(self):
        # The old get-up actor retains its trained gains. Ramp to the standing
        # gains over the same handoff interval as the command interpolation.
        config = self.standing_config
        blend = torch.where(self.phase == Phase.HANDOFF, (self.age.float() / BLEND_TICKS).clamp_max(1.),
                            (self.phase == Phase.STANDING).float())
        damping = self.phase == Phase.FALL_DAMPING
        kp = LEG_KP + blend * (config.leg_kp - LEG_KP)
        kd = LEG_KD + blend * (config.leg_kd - LEG_KD)
        return torch.where(damping, DAMP_KP, kp), torch.where(damping, DAMP_KD, kd), WHEEL_KD + blend * (config.wheel_kd - WHEEL_KD)

    def leg_gains(self):
        return self.motor_gains()[:2]
