"""Flat-ground get-up and standing push episodes for residual PPO."""
import math

import torch
from go2w_supermimic.core.policy import FRAME_DIM, frame, push_history

from .environment import RobotEnv
from .getup_policy import HISTORY, TO_ENV
from .standing_task import physical_state, wheel_stance_bonus


class GetupEnv(RobotEnv):
    def __init__(self, cfg, controller, *, inverted_fraction=0., evaluation=False):
        super().__init__(cfg)
        self.controller = controller.to(self.device)
        self.inverted_fraction = inverted_fraction
        self.evaluation = evaluation
        self.past = self.actions.new_zeros(self.num_envs, FRAME_DIM * HISTORY)
        self.command_zero = self.actions.new_zeros(self.num_envs, 3)
        self.bias_zero = self.actions.new_zeros(self.num_envs, 12)
        self.group = torch.zeros_like(self.remaining)
        self.stable_ticks = torch.zeros_like(self.remaining)
        self.did_get_up = torch.zeros_like(self.remaining, dtype=torch.bool)
        self.settle_ticks = round(.8 / self.step_dt)
        self.hold_ticks = round(.5 / self.step_dt)

    def _reset_idx(self, ids):
        ids = self.robot._ALL_INDICES if ids is None else ids
        ended = ids[self.episode_length_buf[ids] > 0]
        if len(ended):
            stats = {}
            for label, name in enumerate(("standing", "prone", "left", "right", "back")):
                selected = ended[self.group[ended] == label]
                if len(selected):
                    stats[f"{name}/stable_at_end"] = (self.stable_ticks[selected] >= self.hold_ticks).float().mean()
                    if label:
                        stats[f"{name}/ever_stood"] = self.did_get_up[selected].float().mean()
            self.extras["log"] = stats
        super()._reset_idx(ids)
        n = len(ids)
        draw = torch.rand(n, device=self.device)
        # 0 standing regression, 1 folded prone, 2/3 left/right, 4 inverted.
        side = torch.randint(2, 4, (n,), device=self.device)
        group = torch.where(draw < .30, 0, torch.where(draw < .45, 1, side))
        group[draw > 1. - self.inverted_fraction] = 4
        if self.evaluation:
            group = ids % 5
        self.group[ids] = group
        self.applied_wrench[ids] = 0
        self.past[ids] = 0
        self.stable_ticks[ids] = 0
        self.did_get_up[ids] = False
        dropped = ids[group != 0]
        if not len(dropped):
            return
        kind = group[group != 0]
        d = self.robot.data
        root = d.default_root_state[dropped].clone()
        root[:, :3] += self.scene.env_origins[dropped]
        labels = root.new_tensor([0., 0., 90., -90., 180.])
        roll = torch.deg2rad(labels[kind] + torch.empty_like(root[:, 0]).uniform_(-12., 12.))
        root[:, 2] = torch.where(kind == 1, .39, .65) + self.scene.env_origins[dropped, 2]
        root[:, 3:7] = torch.stack((torch.cos(roll / 2), torch.sin(roll / 2),
                                    torch.zeros_like(roll), torch.zeros_like(roll)), 1)
        self.robot.write_root_pose_to_sim(root[:, :7], dropped)
        q = d.default_joint_pos[dropped].clone()
        legs = q[:, self.leg_ids]
        # Front/rear flexion signs differ on the robot.
        folded = legs + legs.sign() * legs.new_tensor([0., .48, .92] * 4)
        legs = torch.where((kind == 1)[:, None], folded, legs)
        limits = d.soft_joint_pos_limits[dropped][:, self.leg_ids]
        q[:, self.leg_ids] = (legs + torch.empty_like(legs).uniform_(-.16, .16)).clamp(
            limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim(q, d.default_joint_vel[dropped], env_ids=dropped)
        self.next_push[dropped] = self.max_episode_length + 1

    def _current_history(self):
        latest = frame(physical_state(self), self.actions, self.command_zero, self.bias_zero)
        return push_history(self.past, latest, HISTORY)

    def _get_observations(self):
        history = self._current_history()
        privileged = torch.cat((history, physical_state(self), self.applied_wrench), dim=1)
        return {"policy": history, "critic": privileged}

    def _pre_physics_step(self, residual):
        self.extras.pop("log", None)
        history = self._current_history()
        self.settling = (self.group != 0) & (self.episode_length_buf < self.settle_ticks)
        effective = self.controller.command(history, residual)
        self.past.copy_(torch.where(self.settling[:, None], 0., history))
        super()._pre_physics_step(torch.where(self.settling[:, None], 0., effective[:, TO_ENV]))

    def _apply_action(self):
        # During release match current position and velocity for zero PD torque.
        d = self.robot.data
        passive = self.settling[:, None]
        target = d.default_joint_pos[:, self.leg_ids] + .25 * self.actions[:, self.leg_slots]
        self.robot.set_joint_position_target(torch.where(passive, d.joint_pos[:, self.leg_ids], target),
                                             joint_ids=self.leg_ids)
        self.robot.set_joint_velocity_target(torch.where(passive, d.joint_vel[:, self.leg_ids], 0.),
                                             joint_ids=self.leg_ids)
        self.robot.set_joint_velocity_target(torch.where(passive, d.joint_vel[:, self.wheel_ids],
                                                        20. * self.actions[:, 3::4]), joint_ids=self.wheel_ids)

    def _get_dones(self):
        # Side/back ground contact is a trainable state. Reset after the full trial.
        return torch.zeros_like(self.did_get_up), self.episode_length_buf >= self.max_episode_length - 1

    def _get_rewards(self):
        state = physical_state(self)
        upright = -state[:, 3]
        height = state[:, 0]
        near_standing = ((upright - .65) / .32).clamp(0, 1)
        planar = self.robot.data.root_link_lin_vel_w[:, :2].norm(dim=1)
        angular = state[:, 7:10].norm(dim=1)
        loads = torch.stack([self.scene.sensors[name].data.force_matrix_w_history[:, :, 0, 0, 2].amax(1)
                             for name in ("FL", "FR", "RL", "RR")], 1)
        steady = ((upright > math.cos(math.radians(15))) & (height > .33) & (planar < .2)
                  & (angular < .5) & (loads >= 10).all(1) & ~self.settling)
        self.stable_ticks = torch.where(steady, self.stable_ticks + 1, 0)
        confirmed = self.stable_ticks >= self.hold_ticks
        first = confirmed & ~self.did_get_up & (self.group != 0)
        self.did_get_up |= confirmed
        # A recovered robot must subsequently handle the same push curriculum.
        self.next_push[first] = self.episode_length_buf[first] + round(1. / self.step_dt)
        rate = (3. * upright + near_standing * (2. * torch.exp(-((height - .46) / .10).square())
                + .35 * wheel_stance_bonus(state)) + 3. * steady.float())
        rate -= .025 * (self.actions - self.previous).square().mean(1)
        rate -= .05 * (self.robot.data.applied_torque[:, self.leg_ids] / 60.).square().mean(1)
        return torch.where(self.settling, 0., rate * self.step_dt + 2. * first)
