import unittest

import numpy as np

from ball_lab.__main__ import suite
from ball_lab.runner import failure, run
from ball_lab.score import MODEL, measure, mj
from ball_lab.sensor import Experiment, Sensor


class Tests(unittest.TestCase):
    def test_delay(self):
        q = np.zeros(26)
        v = np.zeros(24)
        v[0] = 1
        s = Sensor(Experiment(delay_ms=40, predict=True))
        s.read(q, v)
        v[0] = 50
        q[0] = 12
        self.assertAlmostEqual(s.read(q, v)[0][0], 0.02)
        self.assertAlmostEqual(s.read(q, v)[0][0], 0.04)
        self.assertEqual(q[0], 12)

    def test_mask(self):
        pos, vel = Sensor(Experiment(mask="both")).read(np.ones(26), np.ones(24))
        np.testing.assert_allclose(pos, [-0.04, 0])
        np.testing.assert_array_equal(vel, np.zeros(6))

    def test_validation(self):
        with self.assertRaises(ValueError):
            Experiment(delay_ms=15)
        self.assertEqual(len(set(suite())), 69)

    def test_model(self):
        m = mj.MjModel.from_xml_path(str(MODEL))
        self.assertEqual((m.nq, m.nv, m.nu), (26, 24, 12))
        self.assertAlmostEqual(m.opt.timestep, 0.002)
        self.assertEqual(failure(np.zeros(26)), "height")
        self.assertEqual(
            run("step", Experiment(seconds=0.1), model=m)["stop"], "horizon"
        )
        self.assertGreater(measure(m, "lift_0650")["switches"], 5)
