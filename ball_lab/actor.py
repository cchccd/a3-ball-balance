import numpy as np
import torch

from . import WEIGHTS
from .network import POSE, mlp, obs
from .reference import reference


class PPO:
    """The actor sees no phase. Reference variants add a timed residual externally."""

    def __init__(self, name):
        self.model = mlp(12)
        path = WEIGHTS / (name + ".npz")
        with np.load(path, allow_pickle=False) as z:
            self.track = bool(z.get("track", False))
            self.strong = bool(z.get("strong", False))
            self.tick = 0
            self.model.load_state_dict(
                {
                    key: torch.from_numpy(z[key])
                    for key in z.files
                    if key not in ("track", "strong")
                }
            )
        self.model.eval()
        self.previous = torch.zeros(1, 12)
        self.pose = torch.tensor(POSE)

    @torch.inference_mode()
    def command(self, q, v, measurement):
        pos, speed = measurement
        x = obs(
            torch.tensor(q, dtype=torch.float32)[None],
            torch.tensor(v, dtype=torch.float32)[None],
            self.previous,
            self.pose,
        )
        # Keep the original float32 observation arithmetic for exact reproduction.
        x[0, :2] = torch.tensor(pos, dtype=torch.float32).mul(10).clamp(-8, 8)
        x[0, 36:42] = (
            torch.tensor(speed, dtype=torch.float32) * torch.tensor([3, 3, 3, 1, 1, 1])
        ).clamp(-8, 8)
        self.previous = self.model(x).clamp(-2, 2)
        ctrl = self.pose + 0.16 * self.previous
        if self.track:
            ctrl += reference(torch.tensor([float(self.tick)]), self.strong)[0]
        self.tick += 1
        return ctrl[0].numpy()
