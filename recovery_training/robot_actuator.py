"""Robot PD actuators with user-supplied peak torque curves."""
from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import LinearInterpolation, configclass
from isaaclab.utils.types import ArticulationActions


class RobotActuator(IdealPDActuator):
    """Speed limits motoring torque. Braking retains the URDF peak effort."""

    def __init__(self, cfg: RobotActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        curve = torch.tensor(cfg.torque_speed_curve, device=self._device, dtype=torch.float32)
        self._torque_curve = LinearInterpolation(curve[:, 0], curve[:, 1], device=self._device)
        self._joint_vel = torch.zeros_like(self.computed_effort)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self._joint_vel = joint_vel
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        limit = torch.minimum(self._torque_curve.compute(self._joint_vel.abs()), self.effort_limit)
        forward = self._joint_vel >= 0
        return effort.clamp(min=torch.where(forward, -self.effort_limit, -limit),
                            max=torch.where(forward, limit, self.effort_limit))


@configclass
class RobotActuatorCfg(IdealPDActuatorCfg):
    class_type: type = RobotActuator
    torque_speed_curve: list[tuple[float, float]] = MISSING
    """Piecewise-linear (rad/s, Nm) samples, ending at zero torque."""
    motor_profile: str = MISSING
    """Source profile identifier saved with the resolved training configuration."""
