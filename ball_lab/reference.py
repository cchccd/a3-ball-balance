"""Analytic 1.4 Hz knee bend reference for alternating foot lifts."""

import torch


def reference(tick, strong=False):
    wave = torch.sin(tick * (2 * torch.pi * 1.4 / 50))
    lifts = torch.stack((wave, -wave), -1).relu().square()
    template = tick.new_tensor([-0.12, 0.0, 0.0, 0.24, -0.12, 0.0])
    if strong:
        template = template * 2.6
    return (lifts.unsqueeze(-1) * template).flatten(1), lifts * 0.031
