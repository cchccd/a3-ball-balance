import torch
from torch import nn

POSE = [-0.25, -0.055, 0, 0.5, -0.25, -0.094, -0.25, 0.055, 0, 0.5, -0.25, 0.094]


def obs(q, v, prev, pose):
    return torch.cat(
        (
            (q[:, :2] - q[:, 19:21]) * 10,
            (q[:, 2:3] - 2.24) * 10,
            q[:, 4:7] * 8,
            (q[:, 7:19] - pose) * 4,
            v[:, :3] * 3,
            v[:, 3:6],
            v[:, 6:18] * 0.25,
            v[:, 18:21] * 3,
            v[:, 21:24],
            prev,
        ),
        1,
    ).clamp(-8, 8)


def mlp(out):
    net = nn.Sequential(
        nn.Linear(54, 192), nn.ELU(), nn.Linear(192, 128), nn.ELU(), nn.Linear(128, out)
    )
    with torch.no_grad():
        net[-1].weight.mul_(0.02 if out == 12 else 1)
        net[-1].bias.zero_()
    return net
