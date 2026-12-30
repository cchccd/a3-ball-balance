import argparse
from pathlib import Path

import numpy as np
import torch

from ball_lab import WEIGHTS


def export(path, name, track=False, strong=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    np.savez(
        WEIGHTS / (name + ".npz"),
        **{k: v.numpy() for k, v in checkpoint["actor"].items()},
        track=track,
        strong=strong,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("name")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--strong", action="store_true")
    a = parser.parse_args()
    export(a.checkpoint, a.name, a.track or a.strong, a.strong)
