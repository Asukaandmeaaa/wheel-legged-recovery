"""Robot Isaac Lab bridge for the flat-ground SuperMimic learner."""
import torch
from go2w_supermimic.core.policy import FRAME_DIM, frame, push_history
from go2w_supermimic.core.bridge import pose_delta

from .standing_config import apply_standing_impedance, clip_standing_action
from .standing_task import physical_state, standing_reward, strong_recovery_reward, STRONG_FALL_COST

FORMAT = "standing-impulses-v1"


class RobotBridge:
    def __init__(self, env, history_length):
        self.env = env
        self.length = history_length
        canonical_slots = env.canonical_slots
        self.to_env = [canonical_slots.index(i) for i in range(16)]
        self.command = torch.zeros(env.num_envs, 3, device=env.device)
        self.bias = self.command.new_zeros((env.num_envs, 12))
        self.previous = torch.zeros(env.num_envs, 16, device=env.device)
        self.history = self.previous.new_zeros((env.num_envs, FRAME_DIM * history_length))
        self.impedance = env.cfg.wheel_hold is not None or env.cfg.leg_impedance is not None
        if self.impedance:
            self.wheel_offset = self.previous.new_zeros(env.num_envs, 4)
            # Use real joint bounds even when the configured soft margin is zero.
            lower, upper = env.standing_config.action_bounds(
                env.robot.data.default_joint_pos[:1, env.leg_ids], env.robot.data.joint_pos_limits[:1, env.leg_ids])
            self.leg_bounds = (lower * env.action_scales[:12], upper * env.action_scales[:12])
        self.observe(self.state())

    def state(self):
        return physical_state(self.env)

    def pose(self):
        d = self.env.robot.data
        return torch.cat((d.root_link_pos_w[:, :2], d.heading_w[:, None]), -1)

    def observe(self, state):
        latest = frame(state, self.previous[:, self.to_env], self.command, self.bias)
        self.history = push_history(self.history, latest, self.length)

    def applied_action(self, action, state, peak_loads):
        env = self.env
        physical = apply_standing_impedance(action * env.action_scales, self.previous[:, :12] * env.action_scales[:12],
                                            state, env.robot.data.root_link_lin_vel_w[:, :2].norm(dim=1),
                                            peak_loads, self.leg_bounds, self.wheel_offset,
                                            env.cfg.wheel_hold, env.cfg.leg_impedance)
        return physical / env.action_scales

    def step(self, action):
        from isaaclab.utils.math import quat_apply_inverse
        env = self.env
        quat = env.robot.data.root_link_quat_w.clone()
        pose = self.pose()
        if env.cfg.wheel_hold is not None:
            wheel_positions = env.robot.data.joint_pos[:, env.wheel_ids]
        _, _, fallen, timeout, _ = env.step(action[:, self.to_env])
        valid = ~(fallen | timeout)
        if env.cfg.wheel_hold is not None:
            travel = env.robot.data.joint_pos[:, env.wheel_ids] - wheel_positions
            window = env.cfg.wheel_hold["angle_window_rad"]
            self.wheel_offset = torch.where(valid[:, None], (self.wheel_offset - travel).clamp(-window, window), 0.)
        state = self.state()
        delta = pose_delta(pose, self.pose())
        wrench = env.applied_wrench
        force = quat_apply_inverse(quat, wrench[:, :3])
        torque = quat_apply_inverse(quat, wrench[:, 3:6])
        context = torch.cat((force, torque, wrench[:, 6:7]), -1)
        self.previous = torch.where(valid[:, None], action, 0.)
        self.history = self.history.masked_fill(~valid[:, None], 0.)
        self.observe(state)
        return state, delta, context, valid, fallen


def imagined_step(learner, to_env, dt, cfg, settings, bounds, leg_bounds=None):
    fall_cost = STRONG_FALL_COST if cfg.strong_push else 2.0
    lateral_catch = getattr(cfg, "lateral_catch", False)
    hold, impedance = getattr(cfg, "wheel_hold", None), getattr(cfg, "leg_impedance", None)
    scales = settings.scales(learner.actor.norm.mean)
    def step(state, previous, history, pose, previous_loads, command, context, bias):
        action = clip_standing_action(learner.actor(history), bounds)
        if hold is not None or impedance is not None:
            # The flat rollout's auxiliary state carries the encoder error and the initial measured wheel loads.
            offset, measured = pose
            gravity = torch.nn.functional.normalize(state[:, 1:4], dim=1)
            velocity = state[:, 4:7]
            speed = (velocity - (velocity * gravity).sum(1, keepdim=True) * gravity).norm(dim=1)
            action = apply_standing_impedance(action * scales, previous[:, :12] * scales[:12], state, speed,
                                              measured if measured is not None else previous_loads, leg_bounds,
                                              offset, hold, impedance) / scales
        nxt, _ = learner.model(state, action, previous, context)
        if hold is not None or impedance is not None:
            if hold is not None:
                # The model predicts wheel velocity, so integrate it between control ticks.
                travel = .5 * dt * (state[:, 34:38] + nxt[:, 34:38])
                window = hold["angle_window_rad"]
                offset = (offset - travel).clamp(-window, window)
            pose = (offset, None)
        loads = None
        if cfg.strong_push:
            if settings.high_impulse:
                loads = learner.model.wheel_loads(nxt, action)
                if previous_loads is None:
                    previous_loads = learner.model.wheel_loads(state, previous)
            score, survival = strong_recovery_reward(nxt, action, previous, context[:, 6] > 0,
                                                     cfg.posture_reward, cfg.wheel_stance, settings,
                                                     wheel_loads=loads, previous_loads=previous_loads,
                                                     lateral_force=context[:, 1], lateral_catch=lateral_catch,
                                                     prior_state=state if getattr(cfg, "planted_stance", False) else None,
                                                     dt=dt, worst_wheel=getattr(cfg, "push_duration_s", None) is not None)
        else:
            score, survival = standing_reward(nxt, action, previous, settings)
        latest = frame(nxt, action[:, to_env], command, bias, noise=settings.high_impulse)
        history = push_history(history, latest, learner.actor.history)
        return nxt, action, history, pose, loads, dt * score - fall_cost * (1 - survival), survival
    return step
