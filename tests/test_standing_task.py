import math
import unittest

import torch

from recovery_training.standing_config import StandingConfig
from recovery_training.standing_task import strong_recovery_reward


class HighImpulseRewardTest(unittest.TestCase):
    def setUp(self):
        self.cfg = StandingConfig.from_config({"high_impulse": True})
        self.state = torch.zeros(1, 38)
        self.state[:, 0], self.state[:, 3] = .45, -1.
        self.action = torch.zeros(1, 16)
        self.loads = torch.full((1, 4), 80.)

    def score(self, state, loads, pushed=False, prior_loads=None, lateral=0., lateral_catch=False):
        return strong_recovery_reward(state, self.action, self.action, torch.tensor([pushed]), config=self.cfg,
                                      wheel_loads=loads, previous_loads=loads if prior_loads is None else prior_loads,
                                      lateral_force=state.new_tensor([lateral]), lateral_catch=lateral_catch)[0]

    def test_lateral_impulse_rewards_support_on_both_sides(self):
        for one_side in ([80., 0., 80., 0.], [0., 80., 0., 80.]):
            same = self.state.new_tensor([one_side])
            opposite = self.state.new_tensor([[80., 80., 0., 0.]])
            for force in (-800., 800.):
                self.assertGreater(self.score(self.state, opposite, True, lateral=force, lateral_catch=True),
                                   self.score(self.state, same, True, lateral=force, lateral_catch=True))
            torch.testing.assert_close(self.score(self.state, same),
                                       self.score(self.state, same, lateral_catch=True))

    def test_roll_penalty_survives_release_and_favors_righting(self):
        rolling = self.state.clone()
        rolling[:, 2:4] = torch.tensor([-.25, -math.sqrt(1. - .25**2)])
        rolling[:, 7] = 3.
        returning = rolling.clone()
        returning[:, 7] = -3.
        lateral_loads = self.state.new_tensor([[80., 0., 80., 0.]])
        self.assertGreater(self.score(returning, lateral_loads, lateral_catch=True),
                           self.score(rolling, lateral_loads, lateral_catch=True))

    def test_static_load_distribution_at_identical_wheel_centers(self):
        diagonal = torch.tensor([[155., 5., 5., 155.]], requires_grad=True)
        score = self.score(self.state, diagonal)
        self.assertGreater(self.score(self.state, self.loads), score)
        score.backward()
        self.assertTrue((diagonal.grad[0, [1, 2]] > 0).all())
        self.assertTrue((diagonal.grad[0, [0, 3]] < 0).all())

    def test_upright_reward_requires_two_supporting_wheels(self):
        # Changing only outward angular rate changes projected uprightness.
        rolled = self.state.clone()
        rolled[:, 2:4] = torch.tensor([-.5, -math.cos(math.pi / 6)])
        tipping = rolled.clone()
        tipping[:, 7] = 1.
        for loads in (torch.zeros_like(self.loads), torch.tensor([[80., 0., 0., 0.]])):
            torch.testing.assert_close(self.score(rolled, loads, True), self.score(tipping, loads, True))
        self.assertGreater(self.score(rolled, self.loads, True), self.score(tipping, self.loads, True))

    def test_airborne_reach_and_damping_under_push(self):
        state = self.state.clone()
        state[:, 4] = 3.
        air = torch.zeros_like(self.loads)
        whip = state.clone()
        whip[:, 22:34] = 6.
        ground_cost = self.score(state, self.loads, True) - self.score(whip, self.loads, True)
        air_cost = self.score(state, air, True) - self.score(whip, air, True)
        self.assertGreater(ground_cost, 0)
        self.assertGreater(air_cost, ground_cost)
        tucked = state.clone()
        tucked[:, 12:22:3] = torch.tensor([.35, -.35, -.35, .35])
        self.assertGreater(self.score(state, air, True), self.score(tucked, air, True))
        high = state.clone()
        high[:, 0] += .2
        self.assertGreater(self.score(state, self.loads, True), self.score(high, self.loads, True))

    def test_crouch_roll_and_unloading_while_rising(self):
        state = self.state.clone()
        state[:, 0], state[:, 4] = .39, 4.
        slip = self.score(state, self.loads, True)
        state[:, 34:38] = torch.tensor([-1., 1., -1., 1.]) * (4. / .096)
        self.assertGreater(self.score(state, self.loads, True), slip)
        tall = state.clone()
        tall[:, 0] = .53
        self.assertGreater(self.score(state, self.loads, True), self.score(tall, self.loads, True))
        state[:, 6] = .5
        self.assertGreater(self.score(state, self.loads, True),
                           self.score(state, self.loads, True, prior_loads=2*self.loads))

    def test_planted_objective_penalizes_rolling_away_and_unloaded_targets(self):
        def score(state, action, loads, planted):
            return strong_recovery_reward(state, action, self.action, torch.tensor([True]), config=self.cfg,
                                          wheel_loads=loads, previous_loads=loads,
                                          lateral_force=state.new_zeros(1),
                                          prior_state=self.state if planted else None)[0]
        moving = self.state.clone()
        moving[:, 4] = 2.
        moving[:, 34:38] = torch.tensor([-1., 1., -1., 1.]) * (2. / .096)
        def extra(state, action, loads):
            return score(state, action, loads, True) - score(state, action, loads, False)
        self.assertLess(extra(moving, self.action, self.loads), extra(self.state, self.action, self.loads))
        kick = self.action.clone()
        kick[:, :3] = 1.
        unloaded = self.loads.clone()
        unloaded[:, 0] = 0.
        self.assertLess(extra(self.state, kick, unloaded) - extra(self.state, self.action, unloaded),
                        extra(self.state, kick, self.loads) - extra(self.state, self.action, self.loads))

    def test_lateral_hip_step_preserves_thigh_symmetry(self):
        step = self.state.clone()
        step[:, 10] = .12
        self.assertGreater(self.score(step, self.loads, True, lateral=500.), self.score(step, self.loads, True))
        step[:, 10], step[:, 11] = 0., .12
        torch.testing.assert_close(self.score(step, self.loads, True, lateral=500.), self.score(step, self.loads, True))
