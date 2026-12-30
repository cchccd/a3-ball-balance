import time
from dataclasses import asdict

import mujoco as mj
import numpy as np
import torch

from . import MODEL
from .actor import PPO
from .network import POSE
from .sensor import Experiment, Sensor


def failure(q):
    if not np.isfinite(q).all():
        return "nonfinite"
    if not 2.09 <= q[2] <= 2.46:
        return "height"
    if np.sum(q[4:6] ** 2) > 0.054:
        return "tilt"
    if np.sum((q[:2] - q[19:21] + [0.04, 0]) ** 2) > 0.055:
        return "offset"
    if abs(q[6]) > 0.4:
        return "yaw"
    return None


def run(name, cfg=None, live=False, model=None, trace=None):
    cfg = cfg or Experiment()
    torch.set_num_threads(1)
    m = model or mj.MjModel.from_xml_path(str(MODEL))
    d = mj.MjData(m)
    d.qpos[2] = 2.24783
    d.qpos[7:19] = POSE
    actor = PPO(name)
    sensor = Sensor(cfg)
    view = None
    if live:
        from mujoco.viewer import launch_passive

        view = launch_passive(m, d)
        view.cam.distance = 5
        view.cam.azimuth = 139
        view.cam.elevation = -10
    start = time.perf_counter()
    peak = 0
    try:
        for i in range(round(cfg.seconds * 50)):
            if i == 250:
                d.qvel[0] += cfg.kick
            q, v = d.qpos, d.qvel
            d.ctrl[:] = actor.command(q, v, sensor.read(q, v))
            mj.mj_step(m, d, nstep=10)
            if trace is not None:
                trace.append(q.copy())
            peak = max(peak, np.sum(q[4:6] ** 2))
            reason = failure(q)
            if view:
                if not view.is_running():
                    reason = "closed"
                    break
                view.cam.lookat[:] = [q[0], q[1], 1.52]
                view.sync()
                time.sleep(max(0, start + d.time - time.perf_counter()))
            if reason:
                break
    finally:
        if view:
            view.close()
    return dict(
        policy=str(name),
        engine=mj.__version__,
        **asdict(cfg),
        survived=round(d.time, 3),
        stop=reason or "horizon",
        dx=round(float(q[19] - 0.04), 4),
        dy=round(float(q[20]), 4),
        peak_deg=round(float(np.degrees(np.arccos(np.clip(1 - 2 * peak, -1, 1)))), 4),
    )
