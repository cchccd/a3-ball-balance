"""Ground pose shared by both experiments."""

import mujoco as mj
import numpy as np


def init(m, knee=2.28, ank=-0.72, lean=0.1, dist=-0.79):
    d = mj.MjData(m)
    d.qpos[19] = dist
    d.qpos[3:7] = [np.cos(lean / 2), 0, np.sin(lean / 2), 0]
    d.qpos[7:19] = np.tile([-knee - ank - lean, 0, 0, knee, ank, 0], 2)
    mj.mj_forward(m, d)
    feet = np.array(
        [
            d.geom(f"{leg}_foot{i}_collision").xpos.copy()
            for leg in ["left", "right"]
            for i in range(1, 14)
        ]
    )
    d.qpos[2] += 0.015 - min(feet[:, 2])
    mj.mj_forward(m, d)
    return d
