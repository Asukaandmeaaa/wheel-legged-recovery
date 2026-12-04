import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "references/go2w-supermimic"))
from recovery_training.getup_policy import HISTORY, TO_ENV
from recovery_training.recovery_controller import BLEND_TICKS, Phase, RecoveryController
from recovery_training.standing_actor import StandingActor, history_action_slice, initialize_actor
from recovery_training.standing_config import StandingConfig, clip_standing_action


class StandingCommandTest(unittest.TestCase):
    def setUp(self):
        self.cfg = StandingConfig.from_config({"high_impulse": True})
        self.rest = torch.zeros(2, 12)
        self.bounds = torch.stack((self.rest - 2., self.rest + 2.), -1)
        self.ctrl = RecoveryController(self.rest, self.bounds, self.cfg)

    def test_per_joint_physical_command_and_soft_margin(self):
        self.bounds[:, 0, 1] = .2
        action = torch.ones(2, 16)
        limited = clip_standing_action(action, self.cfg.action_bounds(self.rest, self.bounds))
        command = limited * self.cfg.scales(action)
        expected = action.new_tensor([.38, .32, .38] * 4 + [65.] * 4).expand_as(action).clone()
        expected[:, 0] = .2 - math.radians(5.)
        torch.testing.assert_close(command, expected)

    def test_hot_start_preserves_commands_with_nonzero_history(self):
        torch.manual_seed(42)
        source = StandingActor(HISTORY, (32,))
        history = torch.randn(8, source.norm.mean.numel())
        source.norm.update(history)
        with torch.no_grad():
            source.net[-1].weight.mul_(100)
        new = StandingActor(HISTORY, (32,))
        old_cfg = StandingConfig()
        initialize_actor(new, source, old_cfg, self.cfg, TO_ENV)
        actual = new(self.ctrl.standing_observation(history)) * self.ctrl.standing_scale
        # Compare in source units so a wheel rad/s and a leg rad have their own precision.
        torch.testing.assert_close(actual / self.ctrl.getup_scale, source(history))

    def test_recovery_commits_applied_history_through_handoff(self):
        ctrl = self.ctrl
        state = torch.zeros(2, 38)
        state[:, 0], state[:, 3] = .44, -1.
        speed, loads, raw = torch.zeros(2), torch.full((2, 4), 80.), torch.zeros(2, 16)
        ctrl.phase[0], ctrl.streak[0] = Phase.GETUP, BLEND_TICKS - 1
        ctrl.action[0, :12] = 4.
        previous = ctrl.action * ctrl.getup_scale
        blend_from = previous[0].clone()
        for tick in range(BLEND_TICKS + 2):
            desired = torch.full_like(raw, 1. if tick % 2 else -1.)
            history = ctrl.observation(state)
            stand_history = ctrl.standing_observation(history)[:, history_action_slice(HISTORY)]
            torch.testing.assert_close(stand_history[:, -16:], (previous / ctrl.standing_scale)[:, TO_ENV])
            previous = ctrl.command(state, speed, loads, history, desired, raw)
            self.assertEqual(ctrl.phase[0].item(), Phase.HANDOFF if tick < BLEND_TICKS else Phase.STANDING)
            target = desired * ctrl.standing_scale
            torch.testing.assert_close(previous[1], target[1])
            torch.testing.assert_close(previous[0], torch.lerp(blend_from, target[0], min((tick+1)/BLEND_TICKS, 1.)))
        ctrl.reset(torch.tensor([0]))
        self.assertFalse(ctrl.action[0].any())
        torch.testing.assert_close(ctrl.action[1] * ctrl.getup_scale, previous[1])

    def test_fall_switches_on_first_control_tick(self):
        c = self.ctrl
        xy = torch.zeros(2)
        loads = torch.full((2, 4), 80.)
        state = torch.zeros(2, 38)
        state[:, 0] = torch.tensor([.42, .24])
        state[:, 3] = -torch.cos(torch.deg2rad(torch.tensor([59., 47.])))
        c.command(state, xy, loads, c.observation(state), c.action, c.action)
        self.assertTrue((c.phase == Phase.STANDING).all())
        state[:, 3] = -torch.cos(torch.deg2rad(torch.tensor([61., 49.])))
        c.command(state, xy, loads, c.observation(state), c.action, c.action)
        self.assertTrue((c.phase == Phase.FALL_DAMPING).all())

    def test_early_protection_tracks_unloaded_legs_and_returns_to_standing(self):
        ctrl = RecoveryController(self.rest, self.bounds, early_protection=True)
        state = torch.zeros(2, 38)
        state[:, 0] = .44
        state[:, 2:4] = torch.tensor([-math.sin(.7), -math.cos(.7)])
        state[:, 7] = torch.tensor([3., -3.])  # same tilt; the second robot is already righting
        state[:, 10:22] = -.15
        loads = torch.tensor([[0., 140., 0., 140.]]).repeat(2, 1)
        desired = torch.ones(2, 16)

        def step():
            return ctrl.command(state, torch.zeros(2), loads, ctrl.observation(state), desired, desired)

        step()
        self.assertEqual(ctrl.phase.tolist(), [Phase.STANDING, Phase.STANDING])
        entry = step()
        self.assertEqual(ctrl.phase.tolist(), [Phase.PROTECT, Phase.STANDING])
        torch.testing.assert_close(entry[0, :3], state[0, 10:13])
        torch.testing.assert_close(entry[0, 3:6], (desired * ctrl.standing_scale)[0, 3:6])
        state[0, 10:13] = -.22
        protected = step()
        torch.testing.assert_close(protected[0, :3], state[0, 10:13])
        torch.testing.assert_close(ctrl.action * ctrl.getup_scale, protected)
        state[:, 2:4] = torch.tensor([0., -1.])
        state[:, 7] = 0.
        loads.fill_(80.)
        for _ in range(3):
            step()
        self.assertEqual(ctrl.phase.tolist(), [Phase.HANDOFF, Phase.STANDING])
        for _ in range(BLEND_TICKS):
            step()
        self.assertEqual(ctrl.phase.tolist(), [Phase.STANDING, Phase.STANDING])

    def test_unloaded_leg_slew_and_applied_wheel_encoder_feedback(self):
        hold = dict(weight=1., angle_gain=12., angle_window_rad=.3, release_onset=.4)
        impedance = dict(yield_fraction=.4, swing_damping_s=.02, swing_step_rad=.02, loaded_extra_step_rad=.18)
        c = RecoveryController(self.rest, self.bounds, self.cfg, hold, impedance)
        state = torch.zeros(2, 38)
        state[:, 0], state[:, 3] = .44, -1.
        loads = state.new_tensor([[0., 80., 80., 80.]]).expand(2, -1)
        wheels = torch.ones(2, 4) * 10.
        desired = torch.ones(2, 16)
        def step():
            return c.command(state, torch.zeros(2), loads, c.observation(state), desired, desired, wheels)
        first = step()
        torch.testing.assert_close(first[:, :3], torch.full((2, 3), .02))
        torch.testing.assert_close(first[:, 3:6], torch.full((2, 3), .20))
        torch.testing.assert_close(first[:, 12:], torch.zeros(2, 4))
        wheels.add_(1.)
        second = step()
        torch.testing.assert_close(second[:, 12:], torch.full((2, 4), -3.6))
        torch.testing.assert_close(c.action * c.getup_scale, second)
        c.reset(torch.tensor([0]))
        third = step()
        torch.testing.assert_close(third[0, 12:], torch.zeros(4))
        torch.testing.assert_close(third[1, 12:], second[1, 12:])
