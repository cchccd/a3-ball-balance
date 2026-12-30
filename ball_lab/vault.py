"""Ground start and joint-space spline for a two-foot vault."""

import numpy as np

from . import WEIGHTS
from .ground import init

__all__ = ["actions", "actuate", "ctrl", "init", "kn", "plan", "ts"]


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
