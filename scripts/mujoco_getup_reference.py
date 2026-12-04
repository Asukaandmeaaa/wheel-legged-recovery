"""Interactively test a trained Route B actor and its frozen standing controller."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.mujoco_standing import PHYSICS_DT, StandingTest, arrow_viewer
from recovery_training.checkpoint import policy_format
from recovery_training.getup_reference_policy import (
    BC_FORMAT, load_reference_actors,
)
from recovery_training.recovery_controller import DT, IMPACT_HOLD_S, Phase, RecoveryController, WHEEL_KD
from recovery_training.joints import ROBOT_LEG_JOINT_NAMES


class GetupTest(StandingTest):
    def __init__(self, checkpoint, standing_checkpoint=None, *, early_protection=False):
        super().__init__(None)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.getup, self.actor = load_reference_actors(saved, standing_checkpoint)
        self.settings = self.actor.standing_config
        self.standing_label = f"Standing {self.actor.standing_step}" if self.actor.standing_step != 78000 else "78K"
        if self.actor.brace is not None or self.actor.leg_impedance or self.actor.wheel_hold:
            self.standing_label += " (impedance)"
        self.getup_mode = "Get-up BC" if policy_format(saved) == BC_FORMAT else "Get-up PPO"
        self.stance = torch.tensor(self.rest[None, :12], dtype=torch.float32)
        joints = [self.model.joint(name).id for name in ROBOT_LEG_JOINT_NAMES]
        bounds = torch.tensor(self.model.jnt_range[joints], dtype=torch.float32)
        self.fsm = RecoveryController(self.stance, bounds[None], self.settings, self.actor.wheel_hold,
                                      self.actor.leg_impedance, early_protection=early_protection)
        self.lower, self.upper = self.fsm.lower, self.fsm.upper
        self.wheel_kd = WHEEL_KD
        self.reset()

    @property
    def phase(self):
        return Phase(self.fsm.phase.item())

    @property
    def mode(self):
        # Older analysis tools use these controller labels.
        return {Phase.STANDING: self.standing_label, Phase.GETUP: self.getup_mode,
                Phase.HANDOFF: "Handoff", Phase.FALL_DAMPING: "Fall damping", Phase.PROTECT: "Protect"}[self.phase]

    @property
    def target(self):
        return self.fsm.target

    def reset(self):
        super().reset()
        if hasattr(self, "fsm"):
            self.fsm.reset()

    def release(self, quat, leg_angles):
        from scripts.mujoco_standing import mj
        self.reset()
        self.data.qpos[2] = .70
        self.data.qpos[3:7] = quat
        self.data.qpos[self.qpos[:12]] = leg_angles
        mj.mj_forward(self.model, self.data)

    def reset_fallen(self, side, jitter=0.):
        roll = {"left": 90, "right": -90, "back": 180}[side]
        angle = math.radians(roll + jitter) / 2
        self.release([math.cos(angle), math.sin(angle), 0., 0.], self.rest[:12])

    def measured_state(self):
        d = self.data
        state = np.empty(38, dtype=np.float32)
        rotation = d.xmat[self.base].reshape(3, 3)
        state[0] = d.qpos[2]
        state[1:4] = -rotation[2]
        state[4:7] = rotation.T @ d.qvel[:3]
        state[7:10] = d.qvel[3:6]
        state[10:22] = d.qpos[self.qpos[:12]] - self.rest[:12]
        state[22:38] = d.qvel[self.dofs]
        return torch.from_numpy(state)[None]

    @torch.inference_mode()
    def update_policy(self):
        state = self.measured_state()
        speed = torch.tensor([np.linalg.norm(self.data.qvel[:2])], dtype=torch.float32)
        loads = torch.as_tensor(self.loads.max(axis=0), dtype=torch.float32)[None]
        self.history = self.fsm.observation(state)
        standing = self.actor(self.fsm.standing_observation(self.history))
        wheel_q = torch.as_tensor(self.data.qpos[self.qpos[12:]], dtype=state.dtype)[None] if self.fsm.wheel_hold else None
        self.physical_action = self.fsm.command(state, speed, loads, self.history, standing, self.getup(self.history), wheel_q)
        self.action = self.fsm.action
        kp, kd, wheel_kd = self.fsm.motor_gains()
        self.leg_kp, self.leg_kd, self.wheel_kd = kp.item(), kd.item(), wheel_kd.item()
        if self.fsm.early_protection:
            self.limit_unloaded_power = self.phase == Phase.PROTECT or (
                self.phase == Phase.FALL_DAMPING and self.fsm.age.item() <= round(IMPACT_HOLD_S / DT))

    def wheel_stance_text(self):
        return f"Controller: {self.phase.name}    " + super().wheel_stance_text()


SELECTED = ROOT / "runs/recovery_selection/best.pt"
DEFAULT_CHECKPOINT = SELECTED if SELECTED.is_file() else ROOT / "runs/getup_8500_live_ppo_s44/reference_04500.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="learned Route B checkpoint")
    parser.add_argument("--early-protection", action="store_true", help="soften unloaded legs during an outward roll")
    parser.add_argument("--standing-checkpoint", type=Path, help="override the bundled standing policy")
    parser.add_argument("--headless-seconds", type=float, help="step without opening the viewer")
    parser.add_argument("--start", choices=("standing", "left", "right", "back"), default="standing")
    parser.add_argument("--force", type=float, default=475., help="initial arrow-key push in newtons")
    parser.add_argument("--duration", type=float, default=.2, help="push duration in seconds")
    parser.add_argument("--shape", choices=("square", "half-sine"), default="square", help="keyboard push waveform")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or round(args.duration / PHYSICS_DT) < 1:
        parser.error("the push duration must cover at least one physics step")
    torch.set_num_threads(1)
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    test = GetupTest(checkpoint, args.standing_checkpoint, early_protection=args.early_protection)
    test.push_shape = args.shape
    print(f"起身策略 {checkpoint.resolve()}，站立策略 {test.actor.standing_step} 轮", flush=True)
    if args.start != "standing":
        test.reset_fallen(args.start)
    if args.headless_seconds is None:
        arrow_viewer(test, args.force, args.duration, recovery=True)
    else:
        for i in range(round(args.headless_seconds / PHYSICS_DT)):
            if i == round(1. / PHYSICS_DT):
                test.start_push([0., 1.], args.force, args.duration)
            test.step()
            if not np.isfinite(test.data.qpos).all() or not np.isfinite(test.data.qvel).all():
                raise FloatingPointError("Nonfinite MuJoCo state")
        print(f"{test.data.time:.3f} s  {test.phase.name}  {test.settings}  {test.wheel_stance_text()}")
