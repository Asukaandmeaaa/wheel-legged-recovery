"""Flat robot state and differentiable standing task shared by physics and imagination."""
import math
from functools import lru_cache

import torch

from .standing_config import StandingConfig
from .hardware import HARDWARE
from .joints import ROBOT_DEFAULT_JOINT_POS, ROBOT_LEGS


def physical_state(env):
    d = env.robot.data
    return torch.cat((d.root_link_pos_w[:, 2:3], d.projected_gravity_b,
                      d.root_link_lin_vel_b, d.root_link_ang_vel_b,
                      d.joint_pos[:, env.leg_ids] - d.default_joint_pos[:, env.leg_ids],
                      d.joint_vel[:, env.leg_ids], d.joint_vel[:, env.wheel_ids]), -1)


def survival(upright, height, config):
    return (torch.sigmoid((upright - config.upright_limit) / .04)
            * torch.sigmoid((height - config.min_height_m) / .015))


def standing_reward(state, action, previous, config=StandingConfig()):
    gravity = torch.nn.functional.normalize(state[:, 1:4], dim=-1)
    upright = -gravity[:, 2]
    height = state[:, 0]
    planar = state[:, 4:6].square().sum(-1)
    angular = state[:, 7:10].square().sum(-1)
    # A broad recovery gradient plus a sharper bonus near rest.
    score = (1 + 2 * upright + torch.exp(-planar / 0.16)
             + torch.exp(-planar / 0.04 - angular / 0.25)
             - 3 * (height - 0.47).square()
             - 0.02 * (action - previous).square().sum(-1)
             - 0.05 * (state[:, 34:38] / 3).square().mean(-1).clamp_max(10))
    # Near rest prefer the mechanically supported nominal pose and stationary
    # wheels; the cost fades with body motion so the wheels can catch a push.
    quiet = torch.exp(-planar / 0.04 - angular / 0.25)
    score -= quiet * (action[:, :12].square().mean(-1)
                      + 0.005 * (config.wheel_action_scale_rad_s * action[:, 12:] / 3).square().mean(-1))
    # Smooth forms of RobotEnv's two fall thresholds for imagined trajectories.
    return score, survival(upright, height, config)


# Weights are reward rates (per second); the event penalty is per fall.
STRONG_FALL_COST = 4.0


def standing_pose_errors(state):
    """Per-robot mean square errors in rad² for nominal pose and mirrored leg shape."""
    # state already contains measured joint offsets from each leg's own nominal angles.
    fl, fr, rl, rr = state[:, 10:22].reshape(-1, 4, 3).unbind(dim=1)
    # Reflect hip abduction and thigh/calf flexion into FL coordinates using the robot axes.
    legs = torch.stack((fl, -fr, -rl, rr), dim=1)
    return legs.square().mean((1, 2)), (legs - legs.mean(1, keepdim=True)).square().mean((1, 2))


@lru_cache(maxsize=8)
def _leg_geometry(device, dtype):
    # robot.urdf, canonical leg order FL, FR, RL, RR.
    def tensor(values):
        return torch.tensor(values, device=device, dtype=dtype)

    with torch.inference_mode(False):
        front = tensor([1, 1, -1, -1])
        side = tensor([1, -1, 1, -1])
        thigh = tensor([ROBOT_DEFAULT_JOINT_POS[f"{leg}_thigh_joint"] for leg in ROBOT_LEGS])
        calf = tensor([ROBOT_DEFAULT_JOINT_POS[f"{leg}_calf_joint"] for leg in ROBOT_LEGS])
        # MuJoCo nominal PD under load at 4 s, averaged across the mirrored legs.
        x, y, z = HARDWARE["geometry"]["loaded_wheel_center_m"]
        target = torch.stack((front * x, side * y, torch.full_like(front, z)), -1)
    return front, side, thigh, calf, target


def stance_geometry(state):
    """Body-frame wheel centers, their distance squared to target, camber sine, and axle tracks."""
    front, side, thigh_rest, calf_rest, target = _leg_geometry(state.device, state.dtype)
    hip, thigh, calf = state[:, 10:22].reshape(-1, 4, 3).unbind(-1)
    roll = -front * hip
    pitch = -side * (thigh + thigh_rest)
    shin = pitch - side * (calf + calf_rest)
    # Rotate the two leg links about y, then the entire leg about the hip's x axis.
    # Wheel cylinders are offset inward from their joints along the axle.
    geom = HARDWARE["geometry"]
    tip_x = front * geom["wheel_tip_x_m"]
    x = front * geom["hip_x_m"] - geom["thigh_length_m"] * pitch.sin() + tip_x * shin.cos() - geom["calf_length_m"] * shin.sin()
    leg_z = -geom["thigh_length_m"] * pitch.cos() - tip_x * shin.sin() - geom["calf_length_m"] * shin.cos()
    leg_y = side * geom["leg_y_m"]
    sin_roll, cos_roll = roll.sin(), roll.cos()
    y = side * geom["hip_y_m"] + leg_y * cos_roll - leg_z * sin_roll
    z = leg_y * sin_roll + leg_z * cos_roll
    centers = torch.stack((x, y, z), -1)
    gravity = torch.nn.functional.normalize(state[:, 1:4], dim=-1)
    camber_sin = (gravity[:, 1:2] * cos_roll + gravity[:, 2:3] * sin_roll).abs()
    tracks = y[:, ::2] - y[:, 1::2]
    return centers, (centers - target).square().sum(-1), camber_sin, tracks


TARGET_TRACK_M = 2 * HARDWARE["geometry"]["loaded_wheel_center_m"][1]
CAMBER_FREE_SIN = math.sin(math.radians(4))


def wheel_stance_bonus(state, geometry=None):
    _, distance_sq, camber_sin, tracks = stance_geometry(state) if geometry is None else geometry
    # Give the worst wheel half the position score so three good wheels cannot hide one outlier.
    position = 1 / (1 + distance_sq / .05**2)
    camber = 1 / (1 + ((camber_sin - CAMBER_FREE_SIN).clamp_min(0) / .10).square())
    track = 1 / (1 + ((tracks - TARGET_TRACK_M) / .05).square())
    return 4 * (position.mean(1) + position.amin(1)) + 3 * camber.amin(1) + 3 * track.amin(1)


def strong_recovery_reward(state, action, previous, loaded, posture_reward=False, wheel_stance=False,
                          config=StandingConfig(), *, wheel_loads=None, previous_loads=None, lateral_force=None,
                          lateral_catch=False, prior_state=None, dt=.02, worst_wheel=False):
    """Reward remaining upright and stabilizing at any position after a push."""
    gravity = torch.nn.functional.normalize(state[:, 1:4], dim=-1)
    upright = -gravity[:, 2]
    omega = state[:, 7:10]
    # d(-g_z)/dt = (omega x g)_z in body coordinates. An outward tip
    # lowers predicted uprightness before the robot reaches the fall angle.
    upright_rate = omega[:, 0] * gravity[:, 1] - omega[:, 1] * gravity[:, 0]
    projected = (upright + 0.15 * upright_rate).clamp(-1, 1)
    omega_sq = omega.square().sum(-1)
    unloaded = (~loaded).to(state.dtype)

    if config.high_impulse:
        velocity = state[:, 4:7]
        v_up = -(velocity * gravity).sum(-1)
        speed_sq = (velocity + v_up.unsqueeze(-1) * gravity).square().sum(-1)
        speed_gate = ((1.2**2 - speed_sq) / (1.2**2 - .25**2)).clamp(0, 1)
        tilt_gate = ((upright - math.cos(math.radians(35))) /
                     (math.cos(math.radians(18)) - math.cos(math.radians(35)))).clamp(0, 1)
        settle = unloaded * speed_gate * tilt_gate
        height = state[:, 0]
        geometry = stance_geometry(state)
        centers = geometry[0]
        center_z = height[:, None] - (centers * gravity[:, None, :]).sum(-1)
        gap = (center_z - .11).relu()
        # Carrying load and being within reach of the floor must agree for each wheel.
        contact = (wheel_loads / 50.).clamp(0, 1) * (1. - gap / .025).clamp_min(0.)
        best_two = contact.topk(2, dim=1).values
        support, flight = best_two[:, 1], 1. - best_two[:, 0]

        front, side, *_ = _leg_geometry(state.device, state.dtype)
        mirrored = state[:, 10:22].reshape(-1, 4, 3) * (front * side)[None, :, None]
        knee = mirrored[:, :, 2]
        spread = mirrored - mirrored.mean(1, keepdim=True)
        # A lateral push may require an asymmetric hip step. Flexion symmetry stays active.
        hip_allowance = .12 * (lateral_force.abs() / 400.).clamp_max(1.)[:, None]
        asymmetry = ((spread[:, :, 0].abs() - hip_allowance).relu().square().mean(1)
                     + spread[:, :, 1:].square().sum(-1).mean(1)) / 3
        pose = mirrored.square().mean((1, 2))
        leg_speed = state[:, 22:34].square().mean(-1)
        anchors = (-(1. + settle + 3. * flight) * pose / .18**2
                   - (1. + settle + 2. * flight) * asymmetry / .15**2
                   - (1. + settle + 4. * flight) * leg_speed / 4.**2
                   + (.20 + .55 * settle + .25 * flight) * wheel_stance_bonus(state, geometry))

        if lateral_catch:
            # Keep allowing a catch after the external pulse has ended. A straight
            # fore-aft roll can still be supported by just the two front wheels.
            side_motion = torch.maximum(gravity[:, 1].abs() / .35, omega[:, 0].abs() / 3.)
            catch = torch.maximum(side_motion, lateral_force.abs() / 400.).clamp_max(1.)
            left = contact[:, ::2].amax(1)
            right = contact[:, 1::2].amax(1)
            bilateral = torch.minimum(left, right)
            support = torch.lerp(support, bilateral, catch)
            # Allow asymmetric leg placement while a wheel still has purchase.
            # In flight the previous landing-posture and leg-rate costs stay active.
            freedom = catch * (1. - flight)
            anchors = anchors + freedom * (.75 * pose / .18**2 + .85 * asymmetry / .15**2
                                           + .65 * leg_speed / 4.**2)
            # A same-side support pair and increasing roll are a dangerous combination.
            # The body-frame derivative of projected lateral gravity includes yaw coupling.
            lateral_gravity_rate = omega[:, 0] * gravity[:, 2] - omega[:, 2] * gravity[:, 0]
            outward = (gravity[:, 1] * lateral_gravity_rate).relu()
            anchors = anchors - catch * (3. * (1. - bilateral) + 2. * outward)

        dynamic = 1. - settle
        crouch_error = (.35 - height).relu().square() + (height - .44).relu().square()
        height_cost = 35. * torch.lerp(crouch_error, (height - .44).square(), settle)
        # In a supported catch a further 0.16 rad of flexion absorbs the impact.
        flexion = (1. / (1. + ((knee - .16) / .16).square())).mean(1)
        extension = (-knee).relu().square().mean(1)
        static_load = HARDWARE["mass_kg"] * 9.81 / 4.
        balance = (1. / (1. + ((wheel_loads - static_load) / 40.).square())).mean(1)
        weakest = (wheel_loads.amin(1) / static_load).clamp(0, 1)
        # Both the onset of unloading and sustained flight penalize upward motion.
        unloading = ((previous_loads.sum(1) - wheel_loads.sum(1)).relu() / (4 * static_load)).clamp_max(1)
        launch = 5. * torch.maximum(unloading, flight) * (v_up.relu() + v_up.relu().square())

        # No-slip longitudinal speed at each wheel, including the yaw contribution.
        rolling = state[:, 34:38] * (-.096 * side)
        axle_speed = velocity[:, :1] - omega[:, 2:3] * centers[:, :, 1]
        roll_match = (contact / (1. + ((rolling - axle_speed) / 1.5).square())).mean(1)
        delta = (action - previous) * config.scales(action)
        rate_cost = .02 * ((delta[:, :12] / .25).square().sum(1) + (delta[:, 12:] / 20.).square().sum(1))
        wheel_rest = ((state[:, 34:38] / 5.).square().mean(1)
                      + (action[:, 12:] * config.wheel_action_scale_rad_s / 5.).square().mean(1))
        score = (1. + support * (3. * upright + 2. * projected) + anchors
                 - 8. * flight - launch - height_cost - rate_cost
                 + dynamic * (2. * roll_match + 2. * support * flexion - 12. * extension)
                 + settle * (4. * balance + 4. * weakest - .12 * wheel_rest)
                 + unloaded * support * (1.5 * torch.exp(-speed_sq / .36)
                                         + 2. * torch.exp(-speed_sq / .04 - omega_sq / .25)))
        if prior_state is not None:
            # World-relative hub velocity in body axes: trunk translation, rotation
            # about the trunk origin and relative motion from leg articulation.
            relative = (centers - stance_geometry(prior_state)[0]) / dt
            hub = velocity[:, None] + torch.linalg.cross(omega[:, None].expand_as(centers), centers) + relative
            planar_hub = hub - (hub * gravity[:, None]).sum(-1, keepdim=True) * gravity[:, None]
            travel = planar_hub.square().sum(-1).add(.04).sqrt() - .2
            spin = (.096 * state[:, 34:38]).square().add(.04).sqrt() - .2
            # Keep some excursion cost on airborne wheels so shedding contact
            # cannot avoid it. Also discourage driving a leg rapidly while unloaded.
            swing = (1. - contact) * (delta[:, :12].reshape(-1, 4, 3) / .12).square().mean(-1)
            score = (score - dynamic * 2. * roll_match + 5. * contact.mean(1)
                     - ((.35 + .65 * contact) * (5. * travel + 2. * spin)).mean(1)
                     - 2. * swing.mean(1) - 2. * launch)
            if worst_wheel:
                # A single sliding or lifted wheel can fail the four-wheel placement criterion.
                score = score - 3. * travel.amax(1)
        return score, survival(upright, height, config)

    speed_sq = state[:, 4:6].square().sum(-1)
    level = torch.exp(-((1 - upright) / 0.05))
    quiet = level * torch.exp(-speed_sq / 0.04 - omega_sq / 0.25)
    height_error = (state[:, 0] - 0.46).abs().sub(0.05).clamp_min(0)
    score = (1.0 + 3.0 * upright + 2.0 * projected
             - 8.0 * height_error.square()
             + unloaded * (level * torch.exp(-speed_sq / 0.25) + 2.0 * quiet)
             - 0.02 * (action - previous).square().sum(-1)
             - unloaded * quiet * (0.5 * action[:, :12].square().mean(-1)
                                    + 0.1 * (state[:, 34:38] / 5).square().mean(-1).clamp_max(10)))
    if posture_reward:
        pose_mse, symmetry_mse = standing_pose_errors(state)
        # Bounded bonuses with a broad gradient even for the former splayed stance.
        pose_bonus = 3.0 / (1.0 + pose_mse / 0.12**2)
        symmetry_bonus = 1.5 / (1.0 + symmetry_mse / 0.08**2)
        score = score + unloaded * quiet * (pose_bonus + symmetry_bonus)
    if wheel_stance:
        score = score + unloaded * quiet * wheel_stance_bonus(state)
    return score, survival(upright, state[:, 0], config)
