"""Single exported robot policy, with its 78k standing actor and a gated PPO correction."""
import math
import xml.etree.ElementTree as ET

import torch
from torch import nn
from go2w_supermimic.core.policy import FRAME_DIM

from .checkpoint import policy_format
from .standing_actor import StandingActor
from .standing_config import StandingConfig
from .hardware import ASSET_DIR
from .joints import ROBOT_DEFAULT_JOINT_POS, ROBOT_JOINT_NAMES, ROBOT_LEG_JOINT_NAMES, ROBOT_WHEEL_JOINT_NAMES

FORMAT = "getup-ppo-v1"
STANDING_FORMAT = "standing-impulses-v1"
CANONICAL = ROBOT_LEG_JOINT_NAMES + ROBOT_WHEEL_JOINT_NAMES
TO_ENV = [CANONICAL.index(name) for name in ROBOT_JOINT_NAMES]
HISTORY = 5
WIDTHS = (192, 128)


class GetupActor(nn.Module):
    history = HISTORY

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.correction = nn.Sequential(nn.Linear(FRAME_DIM * HISTORY, WIDTHS[0]), nn.ELU(),
                                        nn.Linear(*WIDTHS), nn.ELU(), nn.Linear(WIDTHS[-1], 16))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        urdf = ASSET_DIR / "urdf/robot.urdf"
        joints = {j.get("name"): j.find("limit") for j in ET.parse(urdf).findall("joint")}
        for key in ("lower", "upper"):
            # Effective output uses the original decoder units, 0.25 rad per leg unit.
            bounds = [(float(joints[name].get(key)) - ROBOT_DEFAULT_JOINT_POS.get(name, 0.)) / .25
                      for name in ROBOT_LEG_JOINT_NAMES]
            self.register_buffer(key, torch.tensor(bounds))

    def command(self, history, residual):
        # The original actor history is term-major: omega, projected gravity,
        # joint offsets, joint velocities, previous action, command.
        gravity_z = history[:, 6 * HISTORY - 1]
        leg_end = 18 * HISTORY
        offsets = history[:, leg_end - 12:leg_end]
        tilt_gate = ((gravity_z + .55) / .40).clamp(0, 1)
        folded_gate = ((offsets.abs().amax(1) - .55) / .60).clamp(0, 1)
        gate = torch.maximum(tilt_gate, folded_gate)[:, None]
        original = self.base(history)
        correction = gate * residual.tanh()
        # Up to 1.5 additional radians, bounded by each signed URDF joint limit.
        legs = (original[:, :12] + 6. * correction[:, :12]).clamp(self.lower, self.upper)
        wheels = (original[:, 12:] + correction[:, 12:]).clamp(-1, 1)
        return torch.cat((legs, wheels), dim=-1)

    def forward(self, history):
        return self.command(history, self.correction(history))


def load_controller(checkpoint):
    fmt = policy_format(checkpoint)
    if (fmt not in (FORMAT, STANDING_FORMAT) or checkpoint["env_action_order"] != TO_ENV
            or checkpoint["history"] != HISTORY or checkpoint["actor_wheel_vel"]
            or not math.isclose(checkpoint["dt"], .02)):
        raise ValueError("Expected a compatible robot standing/get-up checkpoint")
    actor = StandingActor(HISTORY, checkpoint["actor_hidden"])
    if "output_gain" in checkpoint["actor"]:
        actor.output_gain = torch.empty_like(checkpoint["actor"]["output_gain"])
    if fmt == FORMAT:
        actor = GetupActor(actor)
    actor.load_state_dict(checkpoint["actor"])
    config = checkpoint.get("config", {})
    actor.standing_config = StandingConfig.from_config(config)
    actor.wheel_hold = config.get("wheel_hold")
    actor.leg_impedance = config.get("leg_impedance")
    if fmt == STANDING_FORMAT:
        actor.configure_brace(config.get("standing_brace"), actor.standing_config)
    return actor.eval()
