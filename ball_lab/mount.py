import argparse

import mujoco as mj
import numpy as np
import torch

from . import MODEL
from .runner import PPO, Experiment, Sensor, failure
from .vault import init, plan


def run(name, seconds=30, dist=-0.79, model=None):
    torch.set_num_threads(1)
    m = model or mj.MjModel.from_xml_path(str(MODEL))
    d = init(m, dist=dist)
    policy = PPO(name)
    sensor = Sensor(Experiment())
    trace = [np.r_[d.time, d.qpos, d.qvel]]
    for command in plan():
        d.ctrl[:] = command
        mj.mj_step(m, d)
        trace.append(np.r_[d.time, d.qpos, d.qvel])
    reason = failure(d.qpos)
    for _ in range(round(50 * seconds)):
        if reason:
            break
        d.ctrl[:] = policy.command(d.qpos, d.qvel, sensor.read(d.qpos, d.qvel))
        for _ in range(10):
            mj.mj_step(m, d)
            trace.append(np.r_[d.time, d.qpos, d.qvel])
        reason = failure(d.qpos)
    return np.array(trace), reason or "horizon"


def metrics(trace):
    r = trace[790:]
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
    p.add_argument("names", nargs="*", default=["catch_0825"])
    p.add_argument("--offset-mm", type=float, default=0.0)
    a = p.parse_args()
    m = mj.MjModel.from_xml_path(str(MODEL))
    print("actor stop hold_s ball_x ball_y tail_speed_m_s max_xy_error_m peak_tilt_deg")
    for name in a.names:
        t, reason = run(name, model=m, dist=-0.79 + a.offset_mm / 1000)
        print(name, reason, metrics(t), flush=True)
