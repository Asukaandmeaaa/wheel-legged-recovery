from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "references/go2w-supermimic"))
from go2w_supermimic.core.policy import FRAME_DIM
from recovery_training.getup_policy import TO_ENV
from recovery_training.standing_config import StandingConfig
from recovery_training.standing_world_model import StandingLearner, StandingReplay
from recovery_training.supermimic import RobotBridge, imagined_step


class WheelLoadDataTest(unittest.TestCase):
    def test_imagination_matches_measured_standing_command_at_replay_seed(self):
        hold = dict(weight=.8, angle_gain=15., angle_window_rad=.35, release_onset=.48)
        impedance = dict(yield_fraction=.2, swing_step_rad=.03, loaded_extra_step_rad=.2, swing_damping_s=.025)
        cfg = SimpleNamespace(wm_hidden=[32], actor_hidden=[16], critic_hidden=[16], history=5, device="cpu",
                              lr=.001, strong_push=True, posture_reward=True, wheel_stance=True,
                              wheel_hold=hold, leg_impedance=impedance)
        learner = StandingLearner(cfg)
        settings = StandingConfig.from_config({"high_impulse": True})
        previous = torch.zeros(2, 16)
        state = torch.zeros(2, 38)
        state[:, 0], state[:, 3], state[:, 4] = .44, -1., .8
        state[:, 22:34], state[:, 34:38] = .4, 2.
        history = torch.randn(2, 5 * FRAME_DIM)
        loads = torch.tensor([[0., 80., 80., 0.], [80., 0., 0., 80.]])
        offset = torch.tensor([[.3, -.2, .1, .05], [-.1, 0., .2, .15]])
        bounds = (-torch.ones(1, 12), torch.ones(1, 12))
        # A replay seed contains actual encoder error and the same four peak loads as the Isaac driver.
        env = SimpleNamespace(cfg=cfg, action_scales=settings.scales(previous),
                              robot=SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_w=state[:, 4:7])))
        bridge = SimpleNamespace(env=env, previous=previous, leg_bounds=bounds, wheel_offset=offset)
        expected = RobotBridge.applied_action(bridge, learner.actor(history), state, loads)
        step = imagined_step(learner, TO_ENV, .02, cfg, settings, None, bounds)
        nxt, applied, _, (next_offset, measured), _, _, _ = step(
            state, previous, history, (offset, loads), None, torch.zeros(2, 3), torch.zeros(2, 7), torch.zeros(2, 12))
        torch.testing.assert_close(applied, expected)
        torch.testing.assert_close(next_offset, (offset - .01 * (state[:, 34:38] + nxt[:, 34:38])).clamp(-.35, .35))
        self.assertIsNone(measured)

    def test_prioritized_windows_keep_ring_order_and_exclude_post_reset_pulses(self):
        replay = StandingReplay(12, 8, "cpu", 0, lateral_replay=True)
        for t in range(16):
            row = {k: v[0].clone().zero_() for k, v in replay.data.items()}
            row["state"][:, 0] = t
            row["state"][:, 1] = torch.arange(8)
            row["valid"].fill_(1)
            row["context"][:2, 1] = -800.
            row["valid"][1] = t != 4
            replay.add(**row)
        torch.manual_seed(917)
        rows = replay.sample(1024, 12, keys=("state",))["state"]
        torch.testing.assert_close(rows[:, 1:, 0] - rows[:, :-1, 0], torch.ones(1024, 11))
        self.assertTrue((rows[:, :, 1] == rows[:, :1, 1]).all())
        self.assertLess((rows[:512, 0, 1] == 0).float().mean(), .25)
        self.assertGreater((rows[512:, 0, 1] == 0).float().mean(), .85)
        self.assertLess((rows[512:, 0, 1] == 1).float().mean(), .1)

    def test_endpoint_labels_follow_ring_and_reset_mask(self):
        replay = StandingReplay(4, 1, "cpu", 0)
        for t in range(6):
            row = {k: v[0].clone().zero_() for k, v in replay.data.items()}
            row["valid"].fill_(t != 4)
            row["next"][:, 0] = t
            row["wheel_loads_n"][:] = 10*t + torch.arange(4)
            replay.add(**row)
        batch = replay.sample_world_model(1, 4)
        torch.testing.assert_close(batch["wheel_loads_n"], batch["next"][:, :, :1]*10 + torch.arange(4))
        cfg = SimpleNamespace(wm_hidden=[32], actor_hidden=[16], critic_hidden=[16], history=5, device="cpu", lr=.001)
        learner = StandingLearner(cfg)
        before = learner.model.load_head[0].weight.clone()
        batch["wheel_loads_n"][:, 2:] = float("nan")
        self.assertTrue(learner.fit(batch) >= 0)
        self.assertTrue(learner.load_loss > 0)
        self.assertFalse(torch.equal(before, learner.model.load_head[0].weight))
        self.assertEqual(learner.skipped_updates, 0)

    def test_imagined_reward_gradient_through_four_wheel_loads(self):
        cfg = SimpleNamespace(wm_hidden=[32], actor_hidden=[16], critic_hidden=[16], history=5, device="cpu", lr=.001,
                              strong_push=True, posture_reward=True, wheel_stance=True)
        learner = StandingLearner(cfg)
        learner.model.requires_grad_(False)
        settings = StandingConfig.from_config({"high_impulse": True})
        step = imagined_step(learner, TO_ENV, .02, cfg, settings, None)
        state = torch.zeros(2, 38)
        state[:, 0], state[:, 3] = .44, -1.
        history = torch.randn(2, 5 * FRAME_DIM)
        _, action, _, _, loads, reward, _ = step(state, torch.zeros(2, 16), history, None, None, torch.zeros(2, 3),
                                                torch.zeros(2, 7), torch.zeros(2, 12))
        load_gradient, = torch.autograd.grad(reward.sum(), loads, retain_graph=True)
        action_gradient, = torch.autograd.grad(loads, action, grad_outputs=load_gradient, retain_graph=True)
        self.assertTrue(torch.isfinite(action_gradient).all())
        self.assertGreater(action_gradient.abs().sum(), 0)
        reward.sum().backward()
        self.assertGreater(learner.actor.net[-1].weight.grad.abs().sum(), 0)
