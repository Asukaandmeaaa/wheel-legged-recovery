from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("mujoco"), "requires the MuJoCo environment")
class MotorEnvelopeTest(unittest.TestCase):
    def test_half_sine_impulse_and_return_to_square(self):
        from scripts.mujoco_standing import PHYSICS_DT, StandingTest
        test = StandingTest(None)
        test.start_push([0, 1], 800., .08, "half-sine")
        self.assertAlmostEqual(test.push_profile.sum() * PHYSICS_DT * test.push[1], 2 * 800 * .08 / np.pi)
        test.start_push([0, 1], 800., .08, "square")
        self.assertIsNone(test.push_profile)

    def test_motoring_and_braking_in_both_directions(self):
        from scripts.mujoco_standing import StandingTest
        test = StandingTest(None)
        test.data.qpos[2] = 2.  # Isolate motor torques from wheel and body contacts.
        fast = np.array([22., -22., 22., -22.] * 3 + [120., -120., 120., -120.])
        test.data.qvel[test.dofs] = fast
        # The first pair asks for further acceleration, the second for braking.
        test.physical_action[:] = test.physical_action.new_tensor([3., -3., -3., 3.] * 3 + [180., -180., -180., 180.])
        test.step()
        expected = test.effort_limits * np.tile([0., 0., -1., 1.], 4)
        np.testing.assert_allclose(test.data.qfrc_applied[test.dofs], expected)
        np.testing.assert_allclose(test.model.dof_damping[test.dofs], 0.)
        np.testing.assert_allclose(test.model.dof_frictionloss[test.dofs], 0.)
