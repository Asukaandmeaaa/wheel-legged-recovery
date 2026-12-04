"""Isaac Lab adapter for the shared robot recovery controller."""
import math
import random as py_random

import torch
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils.math import quat_from_euler_xyz

from .environment import RobotEnv
from .getup_policy import TO_ENV
from .recovery_controller import (AIR_LIMIT_S, ANGLE_MARGIN, DT, Phase, RecoveryController,
                                  SOFT_GRACE_S, SPEED_LIMIT, TORQUE_LIMIT, WHEEL_KD, SAFETY_NAMES, safety_violations, steady)
from .standing_task import physical_state


class ReferenceGetupEnv(RobotEnv):
    SAFETY_NAMES = SAFETY_NAMES

    def _setup_scene(self):
        super()._setup_scene()
        self.scene.sensors["all_contacts"] = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/.*", update_period=self.cfg.sim.dt))

    def __init__(self, cfg, base, *, scenario="mixed", force_n=950., randomize_friction=False):
        super().__init__(cfg)
        self.base = base.to(self.device).eval().requires_grad_(False)
        self.scenario, self.force_n = scenario, force_n
        self.rest = self.robot.data.default_joint_pos[:, self.leg_ids]
        self.bounds = self.robot.data.joint_pos_limits[:, self.leg_ids]
        self.fsm = RecoveryController(self.rest, self.bounds, self.base.standing_config,
                                      getattr(base, "wheel_hold", None), getattr(base, "leg_impedance", None))
        self.physical_command = self.actions.new_zeros(self.num_envs, 16)
        self.robot.actuators["wheels"].damping.fill_(WHEEL_KD)
        self.trial_stats = self.actions.new_zeros(self.num_envs, 7, dtype=torch.bool)
        self.safety_flags = self.actions.new_zeros(self.num_envs, len(self.SAFETY_NAMES), dtype=torch.bool)
        self.stable_ticks = torch.zeros_like(self.remaining)
        self.air_ticks = torch.zeros_like(self.remaining)
        self.challenge_tick = torch.full_like(self.remaining, -1)
        self.challenge_standing = torch.zeros_like(self.remaining, dtype=torch.bool)
        self.drop = torch.zeros_like(self.remaining, dtype=torch.bool)
        self.applied_getup_action = self.drop.clone()
        self.heading = self.actions.new_zeros(self.num_envs)
        self.magnitude = self.heading.clone()
        self.duration = self.remaining.clone()
        self.substep = 0
        self.prev_delta = self.actions.clone()
        self.cost = self.heading.clone()
        self.release_rpy = self.actions.new_zeros(self.num_envs, 3)
        self.first_push = round((2. if scenario == "standing" else 1.) / DT)
        self.push_period = round(2.2 / DT)
        if randomize_friction:
            # PhysX combines the flat ground and robot collider materials. Sample
            # contact materials per robot once, preserving them across its episodes.
            view = self.robot.root_physx_view
            material = view.get_material_properties()
            friction = torch.empty(self.num_envs, 1, 1).uniform_(.6, 1.)
            material[:, :, :2] = friction
            view.set_material_properties(material, torch.arange(self.num_envs, dtype=torch.int32))

    def state(self):
        s = physical_state(self)
        s[:, 0] -= self.scene.env_origins[:, 2]
        return s

    def loads(self):
        return self.peak_wheel_loads()

    def planar_speed(self):
        return self.robot.data.root_link_lin_vel_w[:, :2].norm(dim=1)

    def _reset_idx(self, ids):
        if ids is None:
            ids = self.robot._ALL_INDICES
        super()._reset_idx(ids)
        self.fsm.reset(ids)
        self.trial_stats[ids] = self.safety_flags[ids] = False
        self.air_ticks[ids] = self.stable_ticks[ids] = 0
        self.challenge_tick[ids] = -1
        self.challenge_standing[ids] = False
        self.prev_delta[ids] = 0.
        n = len(ids)
        random = torch.rand(n, 4, device=self.device)
        self.drop[ids] = random[:, 0] < .5 if self.scenario in ("mixed", "validation") else self.scenario == "drop"
        self.heading[ids] = random[:, 1] * (2 * math.pi)
        self.magnitude[ids] = 650. + 550. * random[:, 2] if self.scenario in ("mixed", "validation") else self.force_n
        self.duration[ids] = (8 + (random[:, 3] * 8).long()) if self.scenario in ("mixed", "validation") else round(.2 / DT)
        if self.scenario == "standing":
            self.heading[ids] = (ids % 4) * (math.pi / 2)
        if self.scenario == "push":
            # Stratified headings rotate together with the held-out seed.
            offset = py_random.Random(self.cfg.seed).random()
            self.heading[ids] = (ids.float() + offset) * (2 * math.pi / self.num_envs)
        drop_ids = ids[self.drop[ids]]
        if len(drop_ids):
            angles = (2 * torch.rand(len(drop_ids), 3, device=self.device) - 1)
            angles *= angles.new_tensor([math.pi, math.pi/6, math.pi])
            self.release_rpy[drop_ids] = angles
            pose = self.robot.data.default_root_state[drop_ids, :7].clone()
            pose[:, 2] = .70
            pose[:, :3] += self.scene.env_origins[drop_ids]
            pose[:, 3:7] = quat_from_euler_xyz(*angles.unbind(1))
            self.robot.write_root_pose_to_sim(pose, drop_ids)
            q = self.fsm.lower[drop_ids] + torch.rand_like(self.rest[drop_ids]) * (
                self.fsm.upper[drop_ids] - self.fsm.lower[drop_ids])
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self.leg_ids, env_ids=drop_ids)
            self.fsm.phase[drop_ids] = Phase.FALL_DAMPING

    def _get_observations(self):
        s = self.state()
        obs = self.fsm.observation(s)
        context = torch.stack((self.fsm.phase / 3., self.fsm.age * DT, self.drop.float()), 1)
        return {"policy":obs, "critic":torch.cat((obs, s, context), 1)}

    def _pre_physics_step(self, raw):
        s = self.state()
        self.before_upright, self.before_height = -s[:, 3], s[:, 0]
        history = self.fsm.observation(s)
        with torch.no_grad():
            standing = self.base(self.fsm.standing_observation(history))
            wheel_q = self.robot.data.joint_pos[:, self.wheel_ids] if self.fsm.wheel_hold else None
            self.physical_command = self.fsm.command(s, self.planar_speed(), self.loads(), history, standing, raw, wheel_q)
        self.applied_getup_action.copy_(self.fsm.phase == Phase.GETUP)
        kp, kd, wheel_kd = self.fsm.motor_gains()
        legs = self.robot.actuators["legs"]
        legs.stiffness.copy_(kp[:, None].expand_as(legs.stiffness))
        legs.damping.copy_(kd[:, None].expand_as(legs.damping))
        self.robot.actuators["wheels"].damping.copy_(wheel_kd[:, None])
        super()._pre_physics_step(self.fsm.action[:, TO_ENV])
        self.substep = 0
        self.cost.zero_()
        self.prior_violations = self.safety_flags.any(1)
        self._push()

    def _push(self):
        elapsed = self.episode_length_buf - self.first_push
        if self.scenario == "standing":
            index = elapsed.clamp_min(0) // self.push_period
            on = (elapsed >= 0) & (index < 3) & (elapsed % self.push_period < self.duration)
            heading = self.heading + index * (math.pi / 2)
            magnitude = self.magnitude * on
        else:
            on = ~self.drop & (elapsed >= 0) & (elapsed < self.duration)
            follow = self.episode_length_buf - self.challenge_tick
            challenge = (self.challenge_tick >= 0) & (follow >= 0) & (follow < round(.2 / DT))
            magnitude = self.magnitude * on + 450. * challenge
            heading = self.heading + challenge.float() * (math.pi / 2)
        self.force[:, 0, 0] = magnitude * heading.cos()
        self.force[:, 0, 1] = magnitude * heading.sin()
        self.torque[:, 0, 0] = -.10 * self.force[:, 0, 1]
        self.torque[:, 0, 1] = .10 * self.force[:, 0, 0]
        self.robot.set_external_force_and_torque(self.force, self.torque, body_ids=self.base_id, is_global=True)

    def _apply_action(self):
        if self.substep:
            self._measure()
        self.substep += 1
        self._set_physical_targets(self.physical_command[:, :12], self.physical_command[:, 12:])

    def _measure(self):
        d = self.robot.data
        active = (self.fsm.phase == Phase.GETUP) | (self.fsm.phase == Phase.HANDOFF)
        q = d.joint_pos[:, self.leg_ids]
        margin = torch.minimum(q - self.bounds[...,0], self.bounds[...,1] - q).amin(1)
        speed = d.joint_vel[:, self.leg_ids].abs().amax(1)
        torque = d.applied_torque[:, self.leg_ids].abs().amax(1)
        airborne = self.scene.sensors["all_contacts"].data.net_forces_w[:,:,2].sum(1) < 1.
        self.air_ticks = torch.where(active & airborne, self.air_ticks + 1, 0)
        age = (self.fsm.age - 1) * DT + self.substep * self.physics_dt
        strict = (self.fsm.phase == Phase.HANDOFF) | (age > SOFT_GRACE_S + 1e-6)
        air = self.air_ticks * self.physics_dt
        self.safety_flags |= safety_violations(self.fsm.phase, age, margin, speed, torque, air)
        cost = ((-margin).relu() * 15 + (ANGLE_MARGIN - margin).relu() * strict * 6
                + (speed / SPEED_LIMIT - 1).relu() + (torque / TORQUE_LIMIT - 1).relu()
                + (air - AIR_LIMIT_S).relu() * 10)
        self.cost += cost * active / self.cfg.decimation
        self.trial_stats[:, 0] |= -d.projected_gravity_b[:, 2] < .5

    def _get_dones(self):
        self._measure()
        s = self.state()
        loads = self.loads()
        phase = self.fsm.phase
        self.trial_stats[:, 1] |= phase == Phase.FALL_DAMPING
        self.trial_stats[:, 2] |= phase == Phase.GETUP
        self.trial_stats[:, 3] |= phase == Phase.HANDOFF
        config = self.fsm.standing_config
        settled_loads = self.wheel_loads() if config.high_impulse else loads
        quiet = (phase == Phase.STANDING) & steady(s, self.planar_speed(), settled_loads, config)
        self.stable_ticks = torch.where(quiet, self.stable_ticks + 1, 0)
        stable = self.stable_ticks >= round(.5 / DT)
        recovered = self.trial_stats[:, 3] & stable
        verified = recovered & ~self.trial_stats[:,4]
        self.trial_stats[:,4] |= recovered
        self.trial_stats[:,5] = stable
        due = self.trial_stats[:,3] & (self.stable_ticks >= round(1. / DT)) & (self.challenge_tick < 0)
        self.challenge_tick = torch.where(due, self.episode_length_buf, self.challenge_tick)
        self.challenge_standing = (self.challenge_standing | due) & (phase == Phase.STANDING)
        challenge_done = (self.challenge_tick >= 0) & (self.episode_length_buf - self.challenge_tick == self.push_period)
        passed = challenge_done & self.challenge_standing & stable
        self.trial_stats[:,6] |= passed
        delta = self.actions - self.previous
        progress = 3. * (-s[:,3] - self.before_upright) + 3. * (s[:,0] - self.before_height)
        support = (loads >= 10.).float().mean(1) * (-s[:,3]).clamp_min(0.)
        smooth = .025 * delta.square().mean(1) + .012 * (delta - self.prev_delta).square().mean(1)
        roll = self.robot.data.root_link_ang_vel_w[:, :2].norm(dim=1)
        clean = ~self.safety_flags.any(1)
        first_violation = ~clean & ~self.prior_violations
        self.reward = (self.applied_getup_action * (progress + DT * (.6 * support - .25 - .08 * roll))
                       - DT * (4. * self.cost + smooth * (self.applied_getup_action | (phase == Phase.HANDOFF)))
                       - 2. * first_violation + (5. + 3. * clean) * verified + 8. * passed)
        self.prev_delta = delta
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        if self.scenario == "mixed":
            no_fall = ~self.drop & ~self.trial_stats[:,1] & stable & (self.episode_length_buf > self.first_push + self.push_period)
            return challenge_done | no_fall, timeout
        return torch.zeros_like(timeout), timeout

    def _get_rewards(self):
        return self.reward
