"""Cross-entropy search for the two joint-target splines. Run from the repo root."""

from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco.rollout import rollout

from ball_lab import MODEL
from ball_lab.vault import actions, actuate, ctrl, init, kn, ts

m = mj.MjModel.from_xml_path(str(MODEL))
pool = [mj.MjData(m) for _ in range(12)]
d = init(m)
start = np.r_[0.0, d.qpos, d.qvel]


def sim(w, times, T, s=start):
    return rollout(m, pool, s[None], ctrl(w, times, T), persistent_pool=True)[0]


def opt(mu, sd, fn, n, it, name, seed, floor):
    rng = np.random.default_rng(seed)
    top = mu.copy()
    best = 1e9
    for j in range(it):
        w = mu + sd * rng.normal(size=(n, *mu.shape))
        w[0] = top
        loss, stats = fn(w)
        ix = loss.argsort()[: max(5, n // 9)]
        if loss[ix[0]] < best:
            best = loss[ix[0]]
            top = w[ix[0]].copy()
            np.save(Path("runs") / name, top)
        if j % 5 == 0 or j == it - 1:
            print(name, j, round(best, 4), stats[ix[0]].round(3), flush=True)
        mu = 0.15 * mu + 0.85 * w[ix].mean(0)
        sd = np.maximum(floor, 0.4 * sd + 0.6 * w[ix].std(0))
    return top


base = np.array(
    [
        [-1.75, 1.6, -1.1],
        [-1.4, 1.2, -1.1],
        [-0.8, 0.55, -0.7],
        [0.05, -0.2, -0.2],
        [0.25, -0.4, 0.65],
        [-0.6, 0.65, 0.1],
        [-1.25, 1.75, -0.6],
        [-1.68, 2.36, -0.87],
        [-1.68, 2.36, -0.87],
        [-1.68, 2.36, -0.87],
    ]
)
base = np.pad(base, ((0, 0), (0, 3)))
scale = np.tile([0.37, 0.44, 0.32, 0, 0, 0], (len(base), 1))
scale[6:] = 0


def objective(w):
    r = sim(w, ts, 298, start)[:, -1]
    cost = (
        -9 * r[:, 3]
        + 6 * (r[:, 1] + 0.78) ** 2
        + 1 * (r[:, 27] + 1.4) ** 2
        + 0.35 * r[:, 31] ** 2
        + 16 * (r[:, 6] - 0.15) ** 2
        + 3 * r[:, 28] ** 2
        + 0.4 * r[:, 30] ** 2
        + 40 * (r[:, 20] - (-0.79)) ** 2
        + 3 * (r[:, 4] - 1) ** 2
    )
    return cost, np.c_[r[:, [1, 3, 6, 27, 29, 31, 20]]]


stance = np.array([-0.25, 0.5, -0.25, -0.055, -0.094, 0])
mu = np.array(
    [
        base[-1],
        base[-1],
        [-1.62, 2.34, -0.86, -0.03, -0.06, 0],
        [-1.51, 2.22, -0.82, -0.04, -0.08, 0],
        [-1.27, 1.93, -0.7, -0.04, -0.09, 0],
        [-0.94, 1.46, -0.56, -0.055, -0.09, 0],
        [-0.48, 0.82, -0.34, -0.055, -0.09, 0],
        stance,
        stance,
        stance,
    ]
)
rise_scale = np.tile([0.16, 0.17, 0.16, 0.025, 0.045, 0.01], (len(mu), 1))
rise_scale[0] = 0
rise_scale[7:] *= 0.3


def go(a, T):
    return sim(a, kn, T, initial)


def loss(a, T):
    s = go(a, T)
    r = s[:, T - 101 :: 10]
    dx = r[:, :, 1] - r[:, :, 20] + 0.04
    dy = r[:, :, 2] - r[:, :, 21]
    score = (
        18 * (r[:, :, 3] - 2.24) ** 2
        + 55 * (dx**2 + dy**2)
        + 28 * (r[:, :, 5:7] ** 2).sum(2)
        + 2 * r[:, :, 7] ** 2
        + 0.17 * ((r[:, :, 27:29] - r[:, :, 45:47]) ** 2).sum(2)
        + 0.12 * (r[:, :, 29] ** 2)
        + 0.08 * (r[:, :, 30:33] ** 2).sum(2)
        + 0.05 * (r[:, :, 27:29] ** 2).sum(2)
    )
    score += 0.2 * ((r[:, :, 8:20] - np.tile(stance[[0, 3, 5, 1, 2, 4]], 2)) ** 2).sum(
        2
    )
    return score.mean(1), np.c_[
        dx[:, -1], dy[:, -1], s[:, -1, [3, 5, 6, 27, 28, 29, 45, 46]]
    ]


def loss2(z, T):
    s = rollout(m, pool, initial[None], actuate(z, T), persistent_pool=True)[0]
    r = s[:, T - 90 :: 10]
    dx = r[:, :, 1] - r[:, :, 20] + 0.04
    dy = r[:, :, 2] - r[:, :, 21]
    score = (
        18 * (r[:, :, 3] - 2.244) ** 2
        + 50 * (dx**2 + dy**2)
        + 35 * (r[:, :, 5:7] ** 2).sum(2)
        + 3 * r[:, :, 7] ** 2
        + 0.38 * ((r[:, :, 27:29] - r[:, :, 45:47]) ** 2).sum(2)
        + 0.17 * (r[:, :, 29] ** 2)
        + 0.05 * (r[:, :, 30:33] ** 2).sum(2)
        + 1.15 * (r[:, :, 27:29] ** 2).sum(2)
        + 0.33 * (r[:, :, 45:47] ** 2).sum(2)
    )
    score += 0.12 * (
        (
            r[:, :, 8:20]
            - np.array(
                [
                    -0.25,
                    -0.055,
                    0,
                    0.5,
                    -0.25,
                    -0.094,
                    -0.25,
                    0.055,
                    0,
                    0.5,
                    -0.25,
                    0.094,
                ]
            )
        )
        ** 2
    ).sum(2)
    return score.mean(1), np.c_[
        dx[:, -1], dy[:, -1], s[:, -1, [3, 5, 6, 27, 28, 29, 45, 46]]
    ]


def main():
    global initial
    Path("runs").mkdir(exist_ok=True)
    launch = opt(base, scale, objective, 96, 85, "launch", 125, scale * 0.018)
    initial = sim(launch[None], ts, 290, start)[0, -1]
    top = opt(
        mu, rise_scale, lambda a: loss(a, 400), 72, 55, "rise", 18, rise_scale * 0.025
    )
    top = opt(
        top,
        rise_scale * 0.12,
        lambda a: loss(a, 545),
        72,
        65,
        "rise2",
        19,
        rise_scale * 0.025,
    )
    a = np.pad(top, ((0, 0), (0, 2)))
    sd = np.tile([0.04, 0.04, 0.05, 0.01, 0.014, 0.005, 0.009, 0.009], (10, 1))
    sd[0] = 0
    rise = opt(a, sd, lambda z: loss2(z, 550), 80, 85, "brake", 189, sd * 0.015)
    data = init(m)
    for command in actions(launch, rise):
        data.ctrl[:] = command
        mj.mj_step(m, data)
    np.savez("runs/mount.npz", launch=launch, rise=rise, q=data.qpos, v=data.qvel)


if __name__ == "__main__":
    main()
