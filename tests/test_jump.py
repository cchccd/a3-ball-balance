import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from ball_lab import MODEL, WEIGHTS
from ball_lab.jump import run
from ball_lab.mount_audit import contact_rows


class TestJump(unittest.TestCase):
    def test_from_floor_without_reference(self):
        model = mj.MjModel.from_xml_path(str(MODEL))
        with patch(
            "ball_lab.vault.plan", side_effect=AssertionError("trajectory used")
        ):
            trace, reason = run(model=model)
        self.assertEqual(reason, "horizon")
        self.assertEqual(len(trace), 15611)
        np.testing.assert_allclose(np.diff(trace[:, 0]), 0.002, atol=1e-10)
        np.testing.assert_array_equal(trace[0, 27:], np.zeros(24))
        self.assertLess(trace[0, 3], 0.65)
        contacts = np.array(list(contact_rows(model, trace[:611])))[:, 1:5]
        self.assertTrue(contacts[:80, :2].all(1).any())
        self.assertFalse(contacts[100:300].any())
        self.assertTrue(contacts[300:, 2:].all(1).any())
        self.assertFalse(contacts[300:, :2].any())
        self.assertGreater(trace[610:, 3].min(), 2.09)
        with np.load(WEIGHTS / "rl_reset.npz") as reset:
            np.testing.assert_allclose(trace[610, 1:27], reset["q"], atol=1e-5)
            np.testing.assert_allclose(trace[610, 27:], reset["v"], atol=1e-4)
