"""Robot flat-ground velocity tracking with timed horizontal body forces."""
import math

import torch
from pxr import Gf, PhysicsSchemaTools
import isaaclab.sim as sim
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .standing_config import StandingConfig
from .robot import ROBOT_CFG, ROBOT_JOINT_NAMES
from .joints import ROBOT_LEGS


@configclass
class RobotEnvCfg(DirectRLEnvCfg):
    episode_length_s = 24.0
    decimation = 4
    action_space = 16
    observation_space = 52
    state_space = 0
    sim = sim.SimulationCfg(dt=0.005, render_interval=4)
    scene = InteractiveSceneCfg(num_envs=256, env_spacing=3.0, replicate_physics=True)
    history_frames = 1
    disturbances = True
    curriculum_steps = 24_000
    first_push_s = (1.0, 4.0)
    expanded_leg_actions = False
    scheduled_force = None
    standing_recovery = False
    strong_push = False
    posture_reward = False
    wheel_stance = False
    turn_push = False
    high_impulse = False
    lateral_catch = False
    planted_stance = False
    push_duration_s = None
    wheel_hold = None
    leg_impedance = None
    leg_action_scale_rad = None
    wheel_action_scale_rad_s = None
    max_tilt_deg = 60.
    min_height_m = .25
    leg_soft_margin_deg = None
    leg_kp = 100.
    leg_kd = 2.
    wheel_kd = 1.
    randomize_friction = False
    eval_directions = 4
    push_ceiling_n = 120.0
    scheduled_period_s = None


class RobotEnv(DirectRLEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.ids, names = self.robot.find_joints(ROBOT_JOINT_NAMES, preserve_order=True)
        if names != ROBOT_JOINT_NAMES:
            raise ValueError(f"robot joint order differs: {names}")
        self.base_id, _ = self.robot.find_bodies("base_link")
        self.leg_slots = [i for i in range(16) if i % 4 != 3]
        self.leg_ids = [self.ids[i] for i in self.leg_slots]
        self.standing_config = StandingConfig.from_config(cfg.to_dict())
        if cfg.standing_recovery:
            self.robot.actuators["legs"].stiffness.fill_(self.standing_config.leg_kp)
            self.robot.actuators["legs"].damping.fill_(self.standing_config.leg_kd)
            self.robot.actuators["wheels"].damping.fill_(self.standing_config.wheel_kd)
        self.action_scales = self.standing_config.scales(self.robot.data.default_joint_pos)
        self.leg_action_bounds = None
        if self.standing_config.leg_soft_margin_deg:
            self.leg_action_bounds = self.standing_config.action_bounds(
                self.robot.data.default_joint_pos[:1, self.leg_ids],
                self.robot.data.joint_pos_limits[:1, self.leg_ids])
        if cfg.randomize_friction:
            view = self.robot.root_physx_view
            material = view.get_material_properties()
            material[:, :, :2] = torch.empty(self.num_envs, 1, 1).uniform_(.6, 1.)
            view.set_material_properties(material, torch.arange(self.num_envs, dtype=torch.int32))
        self.wheel_ids = self.ids[3::4]
        self.canonical_slots = self.leg_slots + list(range(3, 16, 4))
        self.actions = torch.zeros(self.num_envs, 16, device=self.device)
        self.previous = self.actions.clone()
        self.normal_loads = self.actions.new_zeros(self.num_envs, 4)
        self.commands = torch.zeros(self.num_envs, 2, device=self.device)
        self.force = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.torque = torch.zeros_like(self.force)
        self.remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.next_push = torch.zeros_like(self.remaining)
        if cfg.standing_recovery:
            self.applied_wrench = torch.zeros(self.num_envs, 7, device=self.device)
        if cfg.strong_push:
            self.push_min = torch.tensor(float("inf"), device=self.device)
            self.push_max = torch.tensor(0., device=self.device)
            self.push_quadrants = torch.zeros(4, dtype=torch.long, device=self.device)
            self.duration_min = torch.full((), torch.iinfo(torch.long).max, device=self.device, dtype=torch.long)
            self.duration_max = torch.zeros_like(self.duration_min)
        if cfg.push_duration_s is not None and cfg.strong_push:
            self.pulses_started = self.remaining.new_zeros(())
            self.pulses_completed = self.remaining.new_zeros(())
            self.pulses_interrupted = self.remaining.new_zeros(())
        if cfg.turn_push:
            self.push_group = torch.zeros_like(self.remaining)
            self.previous_angle = torch.zeros(self.num_envs, device=self.device)
            self.has_previous_push = torch.zeros_like(self.remaining, dtype=torch.bool)
            self.group_pushes = torch.zeros(3, dtype=torch.long, device=self.device)
            self.quarter_turns = torch.zeros((), dtype=torch.long, device=self.device)
        self.n_pushes = 0
        self.n_loaded_steps = 0
        self.training_step = 0
        self.history = torch.zeros(self.num_envs, cfg.history_frames - 1, 52, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(ROBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot"))
        self.scene.articulations["robot"] = self.robot
        # PhysX loses wheel contacts on the former 2-km-wide thin box.
        # The plane collider is infinite; size only sets the display mesh extent.
        ground = "/World/Ground"
        PhysicsSchemaTools.addGroundPlane(self.scene.stage, ground, "Z", 2000.0, Gf.Vec3f(0), Gf.Vec3f(0.5))
        if self.cfg.standing_recovery:
            sim.define_rigid_body_properties(ground, sim.RigidBodyPropertiesCfg(kinematic_enabled=True))
        material = sim.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8)
        if self.cfg.randomize_friction:
            # A unit-friction plane gives each robot its sampled contact coefficient.
            material.static_friction = material.dynamic_friction = 1.
            material.friction_combine_mode = "multiply"
        material.func(ground + "/Material", material)
        sim.bind_physics_material(ground, ground + "/Material")
        if self.cfg.standing_recovery:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            for leg in ROBOT_LEGS:
                sensor = ContactSensorCfg(prim_path=f"/World/envs/env_.*/Robot/{leg}_foot_Link",
                                          history_length=self.cfg.decimation, update_period=self.cfg.sim.dt,
                                          filter_prim_paths_expr=["/World/Ground"])
                self.scene.sensors[leg] = ContactSensor(sensor)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        light = sim.DomeLightCfg(intensity=1600.0)
        light.func("/World/Light", light)

    def wheel_loads(self):
        return torch.stack([self.scene.sensors[leg].data.force_matrix_w_history[:, :, 0, 0, 2]
                            .clamp_min(0).mean(1) for leg in ROBOT_LEGS], dim=1)

    def peak_wheel_loads(self):
        return torch.stack([self.scene.sensors[leg].data.force_matrix_w_history[:, :, 0, 0, 2].amax(1)
                            for leg in ROBOT_LEGS], dim=1)

    def _sample_steps(self, n, low, high):
        return torch.randint(round(low / self.step_dt), round(high / self.step_dt) + 1, (n,), device=self.device)

    def _update_pushes(self):
        due = (self.episode_length_buf == self.next_push).nonzero().flatten()
        self.force[self.remaining == 0] = 0
        self.torque[self.remaining == 0] = 0
        if len(due):
            n = len(due)
            def uniform(low, high):
                return torch.empty(n, device=self.device).uniform_(low, high)
            if self.cfg.strong_push and self.cfg.scheduled_force is None:
                ceiling = self.cfg.push_ceiling_n
                magnitude = uniform(min(200., ceiling), ceiling)
                angle = uniform(-math.pi, math.pi)
                duration = self._sample_steps(n, 0.16, 0.24)
                short_gap = torch.rand(n, device=self.device) < 0.2
                gap = torch.where(short_gap, self._sample_steps(n, 0.4, 1.0), self._sample_steps(n, 2, 5))
                if self.cfg.turn_push:
                    group = self.push_group[due]
                    focus, brief = group == 0, group == 1
                    # Same 2.2 s onset spacing as the benchmark, with random starting heading and turn sign.
                    if self.cfg.high_impulse:
                        # Include exact cardinal headings as well as the continuous circle.
                        cardinal = torch.randint(4, (n,), device=self.device) * (math.pi / 2)
                        angle = torch.where(focus & (torch.rand(n, device=self.device) < .2), cardinal, angle)
                    turn = focus & self.has_previous_push[due]
                    offset = torch.where(torch.rand(n, device=self.device) < .5, -math.pi / 2, math.pi / 2)
                    angle = torch.where(turn, self.previous_angle[due] + offset, angle)
                    angle = (angle + math.pi).remainder(2 * math.pi) - math.pi
                    self.previous_angle[due] = angle
                    self.has_previous_push[due] = True
                    if self.cfg.high_impulse:
                        level = min(1., self.training_step / self.cfg.curriculum_steps)
                        upper = (1 - level) * min(500., ceiling) + level * ceiling
                        focus_force = (1 - level) * uniform(min(400., ceiling), min(500., ceiling)) + level * ceiling
                        random_force = upper * uniform(.5, 1.)
                        light_force = torch.where(torch.rand(n, device=self.device) < .5, 0., uniform(0., min(300., ceiling)))
                        magnitude = torch.where(focus, focus_force, torch.where(brief, random_force, light_force))
                        duration = self._sample_steps(n, .16, .20)
                        if self.cfg.lateral_catch and self.cfg.push_duration_s is None:
                            # Rehearse the full-amplitude short pulse as well as the
                            # long challenge; keep a share of intermediate impulses.
                            short = brief & (torch.rand(n, device=self.device) < .75)
                            duration = torch.where(short, round(.1 / self.step_dt), duration)
                            magnitude = torch.where(short, focus_force, magnitude)
                    else:
                        magnitude = torch.where(focus, uniform(425., 500.), magnitude)
                        magnitude = torch.where(brief, uniform(800., 1000.), magnitude)
                        duration = torch.where(brief, round(.1 / self.step_dt), duration)
                    duration = torch.where(focus, round(.2 / self.step_dt), duration)
                    if self.cfg.planted_stance and self.cfg.push_duration_s is None:
                        # Sample the transition between short kicks and sustained pushes.
                        varied = focus & (torch.rand(n, device=self.device) < .65)
                        duration = torch.where(varied, self._sample_steps(n, .08, .18), duration)
                    gap = torch.where(focus, round(2.0 / self.step_dt), gap)
                    self.group_pushes.scatter_add_(0, group, torch.ones_like(group))
                    self.quarter_turns += turn.sum()
                if self.cfg.push_duration_s is not None:
                    duration.fill_(round(self.cfg.push_duration_s / self.step_dt))
                    self.pulses_started += (magnitude > 0).sum()
                self.duration_min = torch.minimum(self.duration_min, duration.min())
                self.duration_max = torch.maximum(self.duration_max, duration.max())
                self.next_push[due] += duration + gap
                self.push_min = torch.minimum(self.push_min, magnitude.min())
                self.push_max = torch.maximum(self.push_max, magnitude.max())
                quadrant = ((angle + math.pi) * (2 / math.pi)).long().clamp(0, 3)
                self.push_quadrants.scatter_add_(0, quadrant, torch.ones_like(quadrant))
            elif self.cfg.scheduled_force is None:
                sustained = torch.rand(n, device=self.device) < (0.0 if self.cfg.standing_recovery else 0.25)
                level = min(1.0, self.training_step / self.cfg.curriculum_steps)
                magnitude = torch.where(sustained, uniform(10, 10 + 30 * level), uniform(30, 30 + (self.cfg.push_ceiling_n - 30) * level))
                duration = torch.where(sustained, self._sample_steps(n, 8, 12), self._sample_steps(n, 0.15, 0.25))
                angle = uniform(-math.pi, math.pi)
                self.next_push[due] += duration + self._sample_steps(n, 2, 5)
            else:
                magnitude = torch.full((n,), self.cfg.scheduled_force, device=self.device)
                duration = self._sample_steps(n, 0.2, 0.2)
                angle = (due % self.cfg.eval_directions) * (2 * math.pi / self.cfg.eval_directions)
                if self.cfg.scheduled_period_s is None:
                    self.next_push[due] = self.max_episode_length + 1
                else:
                    period = round(self.cfg.scheduled_period_s / self.step_dt)
                    first = round(self.cfg.first_push_s[0] / self.step_dt)
                    index = (self.next_push[due] - first) // period
                    if self.cfg.eval_directions == 4 and not self.cfg.high_impulse:
                        angle = ((due + index) % 4) * (math.pi / 2)
                    else:
                        batch = due.div(self.cfg.eval_directions, rounding_mode="floor")
                        sign = torch.where(batch % 2 == 0, 1, -1)
                        angle = angle + sign * index * (math.pi / 2)
                    self.next_push[due] += period
            self.force[due, 0, 0] = magnitude * angle.cos()
            self.force[due, 0, 1] = magnitude * angle.sin()
            # Equivalent moment for a horizontal force applied above the COM.
            height = 0.10
            self.torque[due, 0, 0] = -height * self.force[due, 0, 1]
            self.torque[due, 0, 1] = height * self.force[due, 0, 0]
            self.remaining[due] = duration
            self.n_pushes += n
        self.n_loaded_steps += int((self.remaining > 0).sum())
        self.robot.set_external_force_and_torque(self.force, self.torque, body_ids=self.base_id, is_global=True)
        if self.cfg.standing_recovery:
            # DirectRLEnv can reset force buffers before step() returns.
            self.applied_wrench[:, :3] = self.force[:, 0]
            self.applied_wrench[:, 3:6] = self.torque[:, 0]
            self.applied_wrench[:, 6] = self.remaining * self.force[:, 0].ne(0).any(-1)
        if self.cfg.push_duration_s is not None and self.cfg.strong_push:
            self.pulses_completed += ((self.remaining == 1) & self.force[:, 0, :2].ne(0).any(1)).sum()
        self.remaining.sub_(1).clamp_min_(0)

    def _pre_physics_step(self, actions):
        if self.cfg.planted_stance:
            from .standing_task import physical_state
            self.pre_push_state = physical_state(self)
        if self.cfg.history_frames > 1:
            self.history = torch.cat((self.history[:, 1:], self._frame().unsqueeze(1)), dim=1)
        self.training_step += 1
        self.previous.copy_(self.actions)
        self.actions.copy_(actions if self.cfg.expanded_leg_actions else actions.clamp(-1, 1))
        if self.leg_action_bounds is not None:
            self.actions[:, self.leg_slots] = self.actions[:, self.leg_slots].clamp(*self.leg_action_bounds)
        if self.cfg.disturbances:
            self._update_pushes()

    def _apply_action(self):
        self._set_physical_targets(self.action_scales[:12] * self.actions[:, self.leg_slots],
                                   self.action_scales[12:] * self.actions[:, 3::4])

    def _set_physical_targets(self, leg_offset, wheel_velocity):
        pose = self.robot.data.default_joint_pos[:, self.leg_ids] + leg_offset
        self.robot.set_joint_position_target(pose, joint_ids=self.leg_ids)
        self.robot.set_joint_velocity_target(wheel_velocity, joint_ids=self.wheel_ids)

    def _frame(self):
        data = self.robot.data
        leg_offset = data.joint_pos[:, self.leg_ids] - data.default_joint_pos[:, self.leg_ids]
        obs = torch.cat((0.25 * data.root_ang_vel_b, data.projected_gravity_b, self.commands, leg_offset,
                         0.05 * data.joint_vel[:, self.ids], self.actions), dim=1)
        return obs

    def _get_observations(self):
        return {"policy": torch.cat((self.history.flatten(1), self._frame()), dim=1)}

    def _get_rewards(self):
        if self.cfg.standing_recovery:
            from .standing_task import physical_state, standing_reward, strong_recovery_reward, STRONG_FALL_COST
            # One endpoint sample feeds the real reward and its matching replay transition.
            previous_loads = self.normal_loads
            self.normal_loads = self.wheel_loads()
            if self.cfg.strong_push:
                from isaaclab.utils.math import quat_apply_inverse
                body_force = quat_apply_inverse(self.robot.data.root_link_quat_w, self.applied_wrench[:, :3])
                score, _ = strong_recovery_reward(physical_state(self), self.actions[:, self.canonical_slots],
                                                  self.previous[:, self.canonical_slots], self.applied_wrench[:, 6] > 0,
                                                  self.cfg.posture_reward, self.cfg.wheel_stance, self.standing_config,
                                                  wheel_loads=self.normal_loads, previous_loads=previous_loads,
                                                  lateral_force=body_force[:, 1], lateral_catch=self.cfg.lateral_catch,
                                                  prior_state=self.pre_push_state if self.cfg.planted_stance else None,
                                                  dt=self.step_dt, worst_wheel=self.cfg.push_duration_s is not None)
                return score * self.step_dt - STRONG_FALL_COST * self.reset_terminated.float()
            score, _ = standing_reward(physical_state(self), self.actions[:, self.canonical_slots],
                                       self.previous[:, self.canonical_slots], self.standing_config)
            return score * self.step_dt - 2 * self.reset_terminated.float()
        data = self.robot.data
        speed_error = (data.root_lin_vel_b[:, 0] - self.commands[:, 0]).square() + data.root_lin_vel_b[:, 1].square()
        yaw_error = (data.root_ang_vel_b[:, 2] - self.commands[:, 1]).square()
        reward = (1 + 2 * torch.exp(-speed_error / 0.16) + torch.exp(-yaw_error / 0.25)
                  - 2 * data.projected_gravity_b[:, :2].square().sum(1)
                  - 3 * (data.root_pos_w[:, 2] - 0.47).square()
                  - 0.05 * data.root_ang_vel_b[:, :2].square().sum(1)
                  - 0.02 * (self.actions - self.previous).square().sum(1)
                  - 1e-5 * data.applied_torque.square().sum(1))
        return reward * self.step_dt - 2.0 * self.reset_terminated.float()

    def _get_dones(self):
        data = self.robot.data
        fallen = (data.root_pos_w[:, 2] < self.cfg.min_height_m) | (data.projected_gravity_b[:, 2] > -self.standing_config.upright_limit)
        return fallen, self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        data = self.robot.data
        root = data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        joint_pos = data.default_joint_pos[env_ids]
        if self.cfg.standing_recovery:
            offsets = torch.empty_like(joint_pos[:, self.leg_ids]).uniform_(-0.02, 0.02)
            joint_pos[:, self.leg_ids] += offsets
        self.robot.write_joint_state_to_sim(joint_pos, data.default_joint_vel[env_ids], env_ids=env_ids)
        self.actions[env_ids] = self.previous[env_ids] = 0
        self.normal_loads[env_ids] = 0
        if self.cfg.push_duration_s is not None and self.cfg.strong_push:
            unfinished = (self.remaining[env_ids] > 0) & self.force[env_ids, 0, :2].ne(0).any(1)
            self.pulses_interrupted += unfinished.sum()
        self.force[env_ids] = self.torque[env_ids] = 0
        self.remaining[env_ids] = 0
        self.history[env_ids] = 0
        self.next_push[env_ids] = self._sample_steps(len(env_ids), *self.cfg.first_push_s)
        if self.cfg.turn_push:
            draw = torch.rand(len(env_ids), device=self.device)
            focus_share = .55 if self.cfg.high_impulse else .6
            self.push_group[env_ids] = (draw >= focus_share).long() + (draw >= .8).long()
            self.has_previous_push[env_ids] = False
        command = torch.rand(len(env_ids), 2, device=self.device) * 2 - 1
        command *= torch.tensor([0.8, 0.8], device=self.device)
        command[torch.rand(len(env_ids), device=self.device) < 0.25] = 0
        if self.cfg.scheduled_force is not None or self.cfg.standing_recovery:
            command.zero_()
        self.commands[env_ids] = command
