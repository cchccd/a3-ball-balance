import argparse
import math
import os
import time
from pathlib import Path

import torch
import warp as wp
from torch import nn

from ball_lab.network import POSE, mlp, obs
from ball_lab.reference import reference

from .gpu import init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["ppo", "step", "track", "lift", "catch", "hold"]
    )
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--until", type=int, default=1200)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--hold-reset", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    N, total, stage = args.envs, args.until, args.stage
    train(args, N, total, stage)


def train(args, N, total, stage):
    T = 32
    torch.manual_seed(417)
    torch.set_float32_matmul_precision("high")
    sim, m = init(N)
    dev = "cuda:0"
    q, v, c, warm = [
        wp.to_torch(getattr(sim.wp_data, k))
        for k in ["qpos", "qvel", "ctrl", "qacc_warmstart"]
    ]
    pose = torch.tensor(POSE, device=dev)
    s0 = torch.tensor(m.qpos0, device=dev, dtype=torch.float32)
    s0[2] = 2.24783
    s0[7:19] = pose
    reset_q, reset_v = s0, torch.zeros_like(v[0])
    if stage in ("catch", "hold"):
        import numpy as np

        from ball_lab import WEIGHTS

        reset_path = (
            (args.hold_reset or WEIGHTS / "rl_reset.npz")
            if stage == "hold"
            else WEIGHTS / "mount.npz"
        )
        with np.load(reset_path) as src:
            reset_q = torch.as_tensor(src["q"], device=dev, dtype=q.dtype)
            reset_v = torch.as_tensor(src["v"], device=dev, dtype=v.dtype)
    q[:] = reset_q
    v[:] = reset_v
    c[:] = pose
    warm.zero_()
    pi = mlp(12).to(dev)
    vf = mlp(1).to(dev)
    params = list(pi.parameters()) + list(vf.parameters())
    optim = torch.optim.Adam(params, lr=0.0005, eps=1e-5)
    prev = torch.zeros(N, 12, device=dev)
    age = torch.zeros(N, device=dev)
    O, A, R, D, V, LP, Adv = [
        torch.empty((T, N, *dim), device=dev)
        for dim in [(54,), (12,), (), (), (), (), ()]
    ]
    t0 = time.time()
    first = 1
    if args.resume:
        ck = torch.load(args.resume, weights_only=True, map_location=dev)
        pi.load_state_dict(ck["actor"])
        vf.load_state_dict(ck["critic"])
        optim.load_state_dict(ck["optim"])
        first = ck["iter"] + 1

    def save(k):
        file = str(args.out / f"{stage}_{k:04}.pt")
        torch.save(
            {
                "actor": pi.state_dict(),
                "critic": vf.state_dict(),
                "optim": optim.state_dict(),
                "iter": k,
            },
            file + ".tmp",
        )
        os.replace(file + ".tmp", file)

    xyz = wp.to_torch(sim.wp_data.geom_xpos)
    last = torch.zeros(N, device=dev)
    air = torch.zeros(N, 2, device=dev)
    peak = air.clone()
    if first == 1:
        save(0)
    for k in range(first, total + 1):
        std = (
            max(0.11, 0.33 - k * 0.00026)
            if stage == "ppo"
            else max(0.12, 0.23 - (k - 500) * 0.00019)
        )
        level = min(1, k / 500)
        with torch.no_grad():
            for j in range(T):
                o = obs(q, v, prev, pose)
                O[j] = o
                mu = pi(o)
                V[j] = vf(o).flatten()
                noise = torch.randn_like(mu)
                a = mu + std * noise
                LP[j] = -0.5 * noise.square().sum(1)
                A[j] = a
                act = a.clamp(-2, 2)
                c[:] = pose + 0.16 * act
                if stage in ("track", "lift"):
                    target, clearance = reference(age, stage == "lift")
                    c.add_(target)
                for _ in range(5):
                    sim.step()
                age += 1
                tilt = q[:, 4:6].square().sum(1)
                off = (q[:, :2] - q[:, 19:21] + s0[19:21]).square().sum(1)
                bad = (
                    (q[:, 2] < 2.09)
                    | (q[:, 2] > 2.46)
                    | (tilt > 0.054)
                    | (off > 0.055)
                    | (q[:, 6].abs() > 0.4)
                    | ~torch.isfinite(v).all(1)
                )
                done = bad | (age >= 1500)
                target_speed = 0.0 if stage in ("catch", "hold") else 0.07 * level
                speed = (v[:, 0] - target_speed).square() + v[:, 1].square()
                ball = (v[:, 18] - target_speed).square() + v[:, 19].square()
                reward = (
                    0.25
                    + 0.35 * torch.exp(-80 * tilt - 55 * off)
                    + 0.18 * torch.exp(-14 * speed)
                    + 0.18 * torch.exp(-12 * ball)
                )
                reward -= (
                    0.006 * v[:, 3:6].square().sum(1)
                    + 0.008 * act.square().sum(1)
                    + 0.008 * (act - prev).square().sum(1)
                )
                gap = (xyz[:, 1:27].view(N, 2, 13, 3) - xyz[:, 27, None, None, :]).norm(
                    dim=-1
                ).amin(2) - 0.615
                if stage in ("ppo", "catch", "hold"):
                    R[j] = torch.where(bad, -torch.ones_like(age), reward.clamp(-1, 1))
                elif stage in ("track", "lift"):
                    err = (gap - clearance).square().sum(1)
                    reward += 0.65 * torch.exp(-4200 * err) + 0.25 * torch.exp(
                        -18 * (q[:, 7:19] - pose - target).square().sum(1)
                    )
                    if stage == "lift":
                        swing = clearance.argmax(1, keepdim=True)
                        lifted = gap.gather(1, swing).flatten()
                        support = gap.gather(1, 1 - swing).flatten()
                        reward += (
                            2.5
                            * (clearance.max(1).values > 0.012)
                            * ((lifted - 0.004) / 0.022).clamp(0, 1)
                            * (support < 0.002)
                        )
                    R[j] = torch.where(bad, -torch.ones_like(age), reward.clamp(-1, 5))
                else:
                    up = gap > 0.002
                    peak = torch.maximum(peak, gap)
                    touchdown = (~up) & (air >= 3) & (peak > 0.009)
                    sign = touchdown[:, 0].float() - touchdown[:, 1].float()
                    alternate = (sign != 0) & (sign != last)
                    last = torch.where(sign != 0, sign, last)
                    reward += alternate.float() * 2.8
                    reward += (
                        0.09
                        * ((gap.max(1).values / 0.018).clamp(0, 1))
                        * (air.max(1).values < 10)
                    )
                    air = (air + 1) * up
                    peak *= up
                    last.masked_fill_(done, 0)
                    air.masked_fill_(done[:, None], 0)
                    peak.masked_fill_(done[:, None], 0)
                    R[j] = torch.where(bad, -torch.ones_like(age), reward.clamp(-1, 4))
                D[j] = done.float()
                q[:] = torch.where(done[:, None], reset_q, q)
                rand = torch.randn(N, 2, device=dev) * (0.008 + 0.035 * level)
                v[:] = torch.where(done[:, None], reset_v, v)
                v[:, :2] = torch.where(done[:, None], rand + reset_v[:2], v[:, :2])
                warm.masked_fill_(done[:, None], 0)
                prev = torch.where(done[:, None], 0.0, act)
                age.masked_fill_(done, 0)
            nv = vf(obs(q, v, prev, pose)).flatten()
            adv = 0
            for j in reversed(range(T)):
                adv = R[j] - V[j] + 0.99 * (1 - D[j]) * (nv + 0.95 * adv)
                Adv[j] = adv
                nv = V[j]
            ret = (Adv + V).flatten()
            norm = (Adv.flatten() - Adv.mean()) / (Adv.std() + 1e-6)
        for epoch in range(4):
            for ids in torch.randperm(N * T, device=dev).chunk(4):
                x = O.flatten(0, 1)[ids]
                mean = pi(x)
                val = vf(x).flatten()
                new = -0.5 * ((A.flatten(0, 1)[ids] - mean) / std).square().sum(1)
                ratio = (new - LP.flatten()[ids]).clamp(-12, 12).exp()
                gain = norm[ids]
                loss = (
                    -torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
                    + 0.05 * (val - ret[ids]).square().mean()
                    + 0.1 * (mean.abs() - 1.8).relu().square().mean()
                )
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
        if k % 10 == 0 or k == first:
            stats = torch.stack(
                [
                    R.mean(),
                    age.mean() * 0.02,
                    age.max() * 0.02,
                    D.sum(),
                    loss.detach(),
                    q[:, 19].mean() - 0.04,
                ]
            ).tolist()
            print(
                k,
                "reward,meanAge,maxAge,resets,loss,ballX",
                *[round(x, 4) for x in stats],
                "fps",
                round(N * T * (k - first + 1) / (time.time() - t0)),
                flush=True,
            )
            if not math.isfinite(stats[4]):
                raise ValueError("nonfinite")
        if k % (25 if stage in ("catch", "hold") else 50) == 0 or k == total:
            save(k)


if __name__ == "__main__":
    main()
