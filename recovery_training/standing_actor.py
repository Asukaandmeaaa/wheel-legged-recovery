"""Robot actor initialization across changes of physical action units."""
import torch
from go2w_supermimic.core.policy import Actor, TERMS
from .joints import ROBOT_JOINT_NAMES, ROBOT_LEG_JOINT_NAMES


class BraceCommand(torch.nn.Module):
    """Shape the standing actor's residual with a compliant stance and limited wheel drive."""

    def __init__(self, profile, settings, history):
        super().__init__()
        self.profile = profile
        self.history = history
        front = torch.tensor([1., 1., -1., -1.])
        side = torch.tensor([1., -1., 1., -1.])
        self.register_buffer("front", front, persistent=False)
        self.register_buffer("side", side, persistent=False)
        self.register_buffer("mirror", front * side, persistent=False)
        stance = (front * side)[:, None] * torch.tensor(profile["stance"])
        self.register_buffer("stance", stance.flatten(), persistent=False)
        slots = [ROBOT_JOINT_NAMES.index(joint) for joint in ROBOT_LEG_JOINT_NAMES]
        self.register_buffer("leg_slots", torch.tensor(slots), persistent=False)
        ratio = settings.scales(front) / front.new_tensor(profile["action_scales"])
        self.register_buffer("ratio", ratio, persistent=False)

    def forward(self, history, raw):
        # Last sample of the term-major gyro, projected gravity and previous applied command.
        gyro = history[:, 3*self.history-3:3*self.history]
        gravity = history[:, 6*self.history-3:6*self.history]
        last = history[:, history_action_slice(self.history)][:, -16:]
        previous = last.index_select(1, self.leg_slots) * self.ratio[:12]
        roll = (-gravity[:, 1:2] + .10 * gyro[:, :1]).clamp(-1, 1)
        pitch = (gravity[:, :1] + .10 * gyro[:, 1:2]).clamp(-1, 1)
        hip, roll_bend, pitch_bend = self.profile["attitude_feedback"]
        bend = roll_bend * roll * self.side + pitch_bend * pitch * self.front
        correction = torch.stack((-hip * roll * self.front, -.55 * bend * self.mirror,
                                  bend * self.mirror), dim=-1).flatten(1)
        raw = raw * self.ratio
        target = (self.stance + self.profile["leg_residual"] * raw[:, :12] + correction).clamp(-1, 1)
        severity = ((torch.maximum(roll.abs(), pitch.abs()) - .20) / .55).clamp(0, 1)
        release = severity * self.profile["balance_blend"]
        target = torch.lerp(target, raw[:, :12], release)
        limit = self.profile["leg_step_limit"]
        legs = previous + (.65 * (target - previous)).clamp(-limit, limit)
        drive = self.profile["wheel_residual"]
        wheels = raw[:, 12:] * (drive + (1 - drive) * release)
        return torch.cat((legs, wheels), dim=1) / self.ratio


class StandingActor(Actor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("output_gain", None)
        self.brace = None

    def configure_brace(self, profile, settings):
        if profile is not None:
            self.brace = BraceCommand(profile, settings, self.history).to(self.norm.mean.device)

    def forward(self, history):
        if self.output_gain is None:
            raw = super().forward(history)
        else:
            logits = self.net(self.norm(history))
            raw = self.output_gain * (logits / self.output_gain).tanh()
        return self.brace(history, raw) if self.brace is not None else raw


def history_action_slice(history_length):
    return slice(sum(TERMS[:4]) * history_length, sum(TERMS[:5]) * history_length)


def history_action_units(canonical_ratio, env_order, history_length):
    """Actor history stores a full actuator-order vector for each control tick."""
    return canonical_ratio[env_order].repeat(history_length)


@torch.no_grad()
def initialize_actor(actor, source, old_settings, new_settings, env_order):
    if source.output_gain is not None:
        actor.output_gain = torch.empty_like(source.output_gain, device=actor.norm.mean.device)
    actor.load_state_dict(source.state_dict())
    scale = old_settings.scales(actor.norm.mean) / new_settings.scales(actor.norm.mean)
    layer = actor.net[-1]
    layer.weight.mul_(scale[:, None])
    layer.bias.mul_(scale)
    # Preserve the entire bounded physical command, including saturated old logits.
    gain = scale if actor.output_gain is None else actor.output_gain * scale
    actor.output_gain = gain.clamp_max(1.)
    columns = history_action_slice(actor.history)
    units = history_action_units(scale, env_order, actor.history)
    actor.norm.mean[columns].mul_(units)
    actor.norm.var[columns].mul_(units.square())
    return actor.output_gain.tolist()
