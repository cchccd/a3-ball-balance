"""Ground start and joint-space spline for a two-foot vault."""

import mujoco as mj
import numpy as np

from . import WEIGHTS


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


def ctrl(w, times, T):
    t = np.arange(T) * 0.002
    i = np.searchsorted(times, t, side="right") - 1
    f = ((t - np.array(times)[i]) / np.diff(times)[i])[None, :, None]
    q = w[:, i] * (1 - f) + w[:, i + 1] * f
    a = np.zeros((len(w), T, 12))
    for k in [0, 6]:
        a[:, :, k : k + 6] = q[:, :, [0, 3, 5, 1, 2, 4]]
        if k:
            a[:, :, k + 1] *= -1
            a[:, :, k + 5] *= -1
            a[:, :, k + 2] *= -1
    return a


ts = [0, 0.045, 0.09, 0.135, 0.18, 0.23, 0.29, 0.385, 0.475, 0.62]
kn = [0, 0.09, 0.18, 0.27, 0.39, 0.51, 0.65, 0.8, 1.0, 1.22]


def actuate(z, T):
    a = ctrl(z[:, :, :6], kn, T)
    time = np.arange(T) * 0.002
    for k in [1, 5]:
        a[:, :, k] += np.array(
            [np.interp(time, kn, col) for col in z[:, :, 6 + (k == 5)]]
        )
        a[:, :, k + 6] += np.array(
            [np.interp(time, kn, col) for col in z[:, :, 6 + (k == 5)]]
        )
    return a


def actions(launch, rise):
    return np.vstack([ctrl(launch[None], ts, 290)[0], actuate(rise[None], 500)[0]])


def plan():
    with np.load(WEIGHTS / "mount.npz") as data:
        return actions(data["launch"], data["rise"])
