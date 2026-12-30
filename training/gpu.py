import time

import mujoco as mj
import torch
import warp as wp
from mjlab.sim import Simulation, SimulationCfg

from ball_lab import ROOT


def init(n):
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
    cfg = SimulationCfg(nconmax=18, njmax=112)
    cfg.mujoco.timestep = 0.004
    cfg.mujoco.cone = "elliptic"
    cfg.mujoco.iterations = 6
    cfg.mujoco.ls_iterations = 8
    m = mj.MjModel.from_xml_path(str(ROOT / "assets" / "train.xml"))
    sim = Simulation(n, cfg, model=m, device="cuda:0")
    return sim, m


if __name__ == "__main__":
    sim, m = init(1024)
    print("ready", sim.use_cuda_graph, sim.data.qpos.shape)
    for j in range(3):
        t = time.time()
        for i in range(100):
            sim.step()
        torch.cuda.synchronize()
        print(time.time() - t, sim.data.qpos[0])
