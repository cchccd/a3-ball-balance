"""Three PPO actors. No reference trajectory or optimized control samples."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from . import MODEL, WEIGHTS
from .actor import PPO as Hold
from .ground import init
from .runner import failure
from .sensor import Experiment, Sensor


def obs(s):
    return torch.from_numpy(
        np.c_[
            s[:, 1] - s[:, 20],
            s[:, 3],
            s[:, 6] * 3,
            s[:, [8, 11, 12]],
            s[:, [27, 29, 31]] * 0.25,
            s[:, [33, 36, 37]] * 0.06,
        ].astype("f")
    )


def command(s, a):
    x = s[:, [8, 11, 12]] + a * np.array([0.66, 0.85, 0.44])
    x = x.clip([-2.48, -0.12, -0.9], [1.0, 2.52, 0.52])
    y = np.zeros((len(s), 6))
    y[:, [0, 3, 4]] = x
    return np.tile(y, (1, 2))


def net(inputs, outputs):
    l = nn.Sequential(
        nn.Linear(inputs, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, outputs),
    )
    l[-1].weight.data.mul_(0.05)
    l[-1].bias.data.zero_()
    return l


def state(s):
    return torch.tensor(
        np.c_[
            s[:, 1] - s[:, 20],
            s[:, 3] - 1.9,
            s[:, 6] * 3,
            s[:, [8, 11, 12]],
            s[:, [27, 29, 31]] * 0.35,
            s[:, [33, 36, 37]] * 0.09,
            s[:, 45],
            s[:, 2] - s[:, 21],
            s[:, 5] * 4,
            s[:, 28],
            s[:, 30] * 0.3,
            s[:, 46],
            s[:, 9],
            s[:, 13],
        ].clip(-5, 5),
        dtype=torch.float32,
    )


def action(s, a, m):
    # Coordinated flexion with independent pitch and frontal-plane control
    a = a.clip(-2, 2)
    hip, knee, ankle = s[:, [8, 11, 12]].T
    k = a[:, 0] * 0.42
    target = np.stack(
        [
            hip - 0.53 * k + 0.17 * a[:, 1],
            a[:, 3] * 0.06,
            0 * k,
            knee + k,
            ankle - 0.43 * k + 0.16 * a[:, 2],
            a[:, 4] * 0.09,
        ],
        axis=1,
    )
    u = np.tile(target, (1, 2))
    u[:, 7] *= -1
    u[:, 11] *= -1
    u[:, [1, 7]] += 0.04 * a[:, 5, None]
    u[:, [5, 11]] += 0.05 * a[:, 6, None]
    return np.clip(u, m.jnt_range[1:13, 0], m.jnt_range[1:13, 1])


def read_actor(path):
    with np.load(path) as z:
        pi = net(z["0.weight"].shape[1], len(z["4.bias"]))
        pi.load_state_dict({k: torch.tensor(z[k]) for k in z.files})
    return pi.eval()


@torch.no_grad()
def run(name="hold_0725", seconds=30, dist=-0.88, model=None, folder=WEIGHTS):
    torch.set_num_threads(1)
    m = model or mj.MjModel.from_xml_path(str(MODEL))
    data = init(m, dist=dist)
    launch = read_actor(folder / "launch_ppo.npz")
    rise = read_actor(folder / "rise_ppo.npz")
    hold = Hold(name) if seconds else None
    sensor = Sensor(Experiment())

    def row():
        return np.r_[data.time, data.qpos, data.qvel]

    trace = [row()]
    reason = None
    for j in range(61 + round(50 * seconds)):
        s = trace[-1][None]
        if j < 21:
            u = command(s, launch(obs(s)).numpy())[0]
        elif j < 61:
            u = action(s, rise(state(s)).numpy(), m)[0]
        else:
            reason = failure(data.qpos)
            if reason:
                break
            u = hold.command(data.qpos, data.qvel, sensor.read(data.qpos, data.qvel))
        data.ctrl[:] = u
        for _ in range(10):
            mj.mj_step(m, data)
            trace.append(row())
    return np.array(trace), reason or failure(data.qpos) or "horizon"


def metrics(trace):
    r = trace[610:]
    end = r[-2500:]
    return np.round(
        [
            r[-1, 0] - r[0, 0],
            r[-1, 20],
            r[-1, 21],
            np.linalg.norm(end[:, 45:47], axis=1).mean(),
            np.linalg.norm(r[:, 1:3] - r[:, 20:22] + [0.04, 0], axis=1).max(),
            np.degrees(2 * np.arcsin(np.linalg.norm(r[:, 5:7], axis=1).max())),
        ],
        4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--actor", default="hold_0725")
    p.add_argument("--offset-mm", type=float, default=0)
    p.add_argument("--folder", type=Path, default=WEIGHTS)
    p.add_argument("--reset-out", type=Path)
    a = p.parse_args()
    trace, why = run(
        a.actor, 0 if a.reset_out else 30, -0.88 + a.offset_mm / 1000, folder=a.folder
    )
    if a.reset_out:
        a.reset_out.parent.mkdir(exist_ok=True, parents=True)
        np.savez(a.reset_out, q=trace[-1, 1:27], v=trace[-1, 27:])
    print("stop, hold_s, final_ball_xy, tail_speed, max_offset, peak_tilt")
    print(why, metrics(trace))
