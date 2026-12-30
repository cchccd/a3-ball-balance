import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import rollout

from ball_lab import MODEL
from ball_lab.ground import init
from ball_lab.jump import action, command, net, obs, read_actor, state

torch.set_num_threads(1)
torch.manual_seed(73)

xml = (
    MODEL.read_text()
    .replace('meshdir="meshes"', f'meshdir="{MODEL.parent.as_posix()}/meshes"')
    .replace(
        "</mujoco>",
        """<sensor><subtreecom body="pelvis_link"/><subtreelinvel body="pelvis_link"/><subtreeangmom body="pelvis_link"/></sensor></mujoco>""",
    )
)
m = mj.MjModel.from_xml_string(xml)
pool = [mj.MjData(m) for _ in range(12)]
d = init(m, dist=-0.88)
start = np.r_[0.0, d.qpos, d.qvel]


def advance(s, u, steps=10):
    y, g = rollout(
        m,
        pool,
        s,
        np.broadcast_to(u[:, None], (len(s), steps, 12)).copy(),
        persistent_pool=True,
    )
    return y[:, -1].copy(), g[:, -1].copy()


class PPO:
    """Fixed-variance Gaussian PPO on finite episodes. Row zero is evaluation only."""

    def __init__(self, ni, no, lr=0.0014):
        self.pi = net(ni, no)
        self.v = net(ni, 1)
        self.opt = torch.optim.Adam(
            [
                {"params": self.pi.parameters(), "lr": lr},
                {"params": self.v.parameters(), "lr": 0.006},
            ]
        )

    def step(self, o, std):
        with torch.no_grad():
            mu = self.pi(o)
            e = torch.randn_like(mu)
            a = mu + std * e
            return a, [o, a, -0.5 * e.square().sum(-1), self.v(o).flatten()]

    def update(self, buf, std):
        o, a, lp, v, r = [torch.stack(col) for col in zip(*buf)]
        adv = torch.zeros_like(r)
        g = 0
        nv = 0
        for j in reversed(range(len(r))):
            g = r[j] + 0.995 * nv - v[j] + 0.97 * g
            adv[j] = g
            nv = v[j]
        ret = (adv + v).flatten()
        gain = (adv.flatten() - adv.mean()) / (adv.std() + 1e-6)
        o = o.flatten(0, 1)
        a = a.flatten(0, 1)
        lp = lp.flatten()
        for _ in range(5):
            for ix in torch.randperm(len(o)).chunk(2):
                mu = self.pi(o[ix])
                pred = self.v(o[ix]).flatten()
                ratio = (
                    (-0.5 * ((a[ix] - mu) / std).square().sum(1) - lp[ix])
                    .clamp(-10, 10)
                    .exp()
                )
                loss = (
                    -torch.minimum(
                        ratio * gain[ix], ratio.clamp(0.8, 1.2) * gain[ix]
                    ).mean()
                    + 0.3 * (pred - ret[ix]).square().mean()
                    + 0.1 * (mu.abs() - 1.55).relu().square().mean()
                )
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()


def save(pi, name):
    np.savez(
        "runs/" + name + ".npz",
        **{k: v.detach().numpy() for k, v in pi.state_dict().items()},
    )


def launch(refine, updates):
    """Learn lift, approach speed, low angular momentum and a late tuck."""
    agent = PPO(12, 3, lr=0.0005 if refine else 0.0014)
    if refine:
        agent.pi.load_state_dict(read_actor(Path("runs/seed.npz")).state_dict())
    best = -1e6
    for k in range(updates):
        N = 96
        std = max(0.055, (0.14 if refine else 0.49) * 0.995**k)
        s = np.tile(start, (N, 1))
        buf = []
        prev = 0
        for i in range(21):
            a, b = agent.step(obs(s), std)
            a[0] = agent.pi(obs(s[:1])).detach()
            s, z = advance(s, command(s, a.numpy()))
            _x, _y, h, vx, vy, vz, ax, ay, _az = z.T
            apex = h + np.maximum(0, vz) ** 2 / 19.62
            val = (
                6 * apex
                - (4.5 if refine else 0.74) * (vx + (1.14 if refine else 1.18)) ** 2
                - 0.003 * (ay - 1) ** 2
                - 0.5 * vy**2
                - 1.8 * s[:, 6] ** 2
                - 0.002 * ax**2
            )
            if i >= 10:
                val -= min(1, (i - 9) / 9) * (
                    0.48 * (s[:, 8] + 1.58) ** 2
                    + 0.5 * (s[:, 11] - 2.28) ** 2
                    + 0.15 * (s[:, 12] + 0.74) ** 2
                    + 9 * (s[:, 6] - 0.075) ** 2
                    + 0.005 * (ay - 1) ** 2
                )
                val -= np.minimum(3, 4 * abs(s[:, 45]) + 15 * abs(s[:, 20] + 0.88))
            r = val - prev
            prev = val
            buf.append(b + [torch.tensor(r, dtype=torch.float32)])
        if val[0] > best:
            best = val[0]
            save(agent.pi, "launch_ppo" if refine else "seed")
        if k % 10 == 0:
            print(
                k,
                np.round(
                    [best, val.mean(), val[0], apex[0], vx[0], ay[0], s[0, 6], s[0, 3]],
                    3,
                ),
                flush=True,
            )
        agent.update([[col[1:] for col in row] for row in buf], std)


@torch.no_grad()
def flight(name="launch_ppo", verbose=False):
    pi = read_actor(Path("runs") / (name + ".npz"))
    s = start[None].copy()
    for i in range(21):
        a = pi(obs(s)).numpy()
        s, z = advance(s, command(s, a))
        if verbose and i % 4 == 0:
            print(s[0, [0, 1, 3, 6, 8, 11, 12, 20]].round(2), z.round(2))
    return s


def train(name, updates):
    """Learn contact and extension from the launch policy's final state."""
    seed = flight()
    agent = PPO(20, 7, lr=0.0013)
    best = -1e6
    for k in range(updates):
        N = 60
        std = max(0.06, 0.34 * 0.995**k)
        s = np.tile(seed, (N, 1))
        buf = []
        score = 0
        T = 52
        for i in range(T):
            o = state(s)
            a, b = agent.step(o, std)
            a[0] = agent.pi(o[:1]).detach()
            s, _z = advance(s, action(s, a.numpy(), m))
            h = s[:, 3]
            x = s[:, 1] - s[:, 20] + 0.04
            y = s[:, 2] - s[:, 21]
            lean = s[:, 5] ** 2 + s[:, 6] ** 2
            off = x**2 + y**2
            r = (
                1.8 * np.clip(h - 1.6, -0.65, 0.65)
                + 0.8 * np.exp(-25 * off - 14 * lean)
                + 0.5 * np.exp(-18 * (h - 2.24) ** 2)
            )
            r -= np.minimum(
                1.7,
                2 * off
                + 2.5 * lean
                + 0.018 * (s[:, 31] ** 2 + s[:, 30] ** 2)
                + 0.04 * s[:, 29] ** 2,
            )
            r -= 0.004 * (a.numpy() ** 2).sum(1)
            if i >= 32:
                r += 0.55 * np.exp(
                    -6 * (s[:, 27] ** 2 + s[:, 28] ** 2)
                    - 4 * (s[:, 45] ** 2 + s[:, 46] ** 2)
                    - 10 * off
                )
            score += r * (1 if i >= 30 else 0.35)
            buf.append(b + [torch.tensor(r, dtype=torch.float32)])
        if score[0] > best:
            best = score[0]
            save(agent.pi, name)
        if k % 10 == 0:
            print(
                k,
                np.round(
                    [
                        best,
                        score.mean(),
                        score[0],
                        h[0],
                        x[0],
                        y[0],
                        s[0, 6],
                        s[0, 27],
                        s[0, 45],
                    ],
                    3,
                ),
                flush=True,
            )
        agent.update([[col[1:] for col in row] for row in buf], std)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["launch", "refine", "rise"])
    parser.add_argument("--updates", type=int)
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    if args.stage == "rise":
        train("rise_ppo", args.updates or 111)
    else:
        launch(
            args.stage == "refine",
            args.updates or (155 if args.stage == "refine" else 284),
        )
