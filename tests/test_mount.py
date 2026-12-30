"""Integration check from the floor through the PPO handoff."""

import unittest

import mujoco as mj
import numpy as np

from ball_lab import MODEL, WEIGHTS
from ball_lab.mount import run
from ball_lab.mount_audit import contact_rows


class MountTest(unittest.TestCase):
    def test_continuity(self):
        model = mj.MjModel.from_xml_path(str(MODEL))
        trace, reason = run("catch_0825", seconds=30, model=model)
        self.assertEqual(reason, "horizon")
        self.assertEqual(len(trace), 15791)
        np.testing.assert_allclose(np.diff(trace[:, 0]), 0.002, atol=1e-10)
        np.testing.assert_array_equal(trace[0, 27:], np.zeros(24))
        self.assertLess(trace[0, 3], 0.65)
        flags = np.array(list(contact_rows(model, trace[:791])))[:, 1:5]
        self.assertTrue(flags[:85, :2].all(1).any())
        self.assertFalse(flags[100:300].any())
        self.assertTrue(flags[300:, 2:].all(1).any())
        self.assertFalse(flags[300:, :2].any())
        self.assertGreater(trace[790:, 3].min(), 2.09)
        with np.load(WEIGHTS / "mount.npz") as data:
            np.testing.assert_allclose(trace[790, 1:27], data["q"], atol=1e-5)
            np.testing.assert_allclose(trace[790, 27:], data["v"], atol=1e-4)
