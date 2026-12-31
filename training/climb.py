"""Run from the repository root. Retraining writes to runs/ only."""

from ball_lab.climb import Path, ext, features, np, read_actor, run, stages, step

from .jump import PPO, save, torch


def learn(stages, name, T, N, reward, seed=27, lr=0.0015, start=0.5, init=None):
    torch.manual_seed(seed)
    S = run(stages)
    agent = PPO(23, 8, lr)
    if init:
        agent.pi.load_state_dict(read_actor(Path("runs/" + init + ".npz")).state_dict())
    best = -1e9
    for j in range(N):
        s = np.tile(S, (40, 1))
        std = max(0.07, start * 0.994**j)
        prev = 0
        score = 0
        buf = []
        touch = 0
        flight = 0
        for i in range(T):
            o = features(s)
            a, b = agent.step(o, std)
            a[0] = agent.pi(o[:1]).detach()
            s, z, f = step(s, ext(s, a.numpy()))
            h = np.minimum(f[:, 0], f[:, 3]).clip(0, 60) / 60
            touch += h
            air = f.sum(1) < 4
            flight += air
            v, r = reward(s, z, f, h, air, i)
            r = r + v - prev - 0.001 * (a.numpy() ** 2).sum(1)
            prev = v
            score += r
            buf.append(b + [torch.tensor(r, dtype=torch.float32)])
        if score[0] > best:
            best = score[0]
            save(agent.pi, name)
        if j % 10 == 0:
            print(
                j,
                np.round(
                    [
                        best,
                        score.mean(),
                        score[0],
                        s[0, 25] - z[0, 0],
                        z[0, 2],
                        s[0, 3],
                        s[0, 6],
                        s[0, 25],
                        touch[0],
                        flight[0],
                        z[0, 3],
                        z[0, 5],
                    ],
                    3,
                ),
                flush=True,
            )
        agent.update([[c[1:] for c in row] for row in buf], std)


def load(s, z, f, h, air, i):
    v = (
        11 * z[:, 2]
        + 2 * z[:, 3]
        + 2.9 * z[:, 5]
        - 0.64 * (z[:, 3] - 1.5) ** 2
        - 0.35 * (z[:, 5] - 2.8) ** 2
        - 0.4 * s[:, 55] ** 2
        - 0.0014 * (z[:, 7] - 6) ** 2
        - 4 * (s[:, 6] - 0.4) ** 2
    )
    return v, 0.12 * h - 0.62 * air - 1.5 * np.abs(z[:, 11] - 1.22)


def press(s, z, f, h, air, i):
    gap = s[:, 25] - z[:, 0]
    v = (
        16 * z[:, 2]
        - 20 * gap
        + 2 * z[:, 3]
        + 2.3 * z[:, 5]
        - 0.33 * (z[:, 3] - 1.5) ** 2
        - 0.3 * (z[:, 5] - 1.7) ** 2
        - 0.55 * s[:, 55] ** 2
        - 0.0007 * (z[:, 7] - 5) ** 2
        - 6 * (s[:, 6] - 0.55) ** 2
        + z[:, 17]
    )
    lost = (z[:, 17] > 0.105) & (h < 0.05)
    return v, 0.39 * h - 0.55 * lost - 3 * np.abs(z[:, 11] - 1.22) - 1.5 * np.maximum(
        0, 0.14 - z[:, 16]
    )


def grip(s, z, f, h, air, i):
    v, r = press(s, z, f, h, air, i)
    return v, r + (0.8 if 3 <= i <= 7 else 0.18) * h - 0.95 * (h < 0.03) * (i >= 4)


def tuck(s, z, f, h, air, i):
    gap = s[:, 25] - z[:, 0]
    dx = s[:, 25] - z[:, 15]
    v = (
        12 * z[:, 2]
        - 15 * abs(gap)
        + 1.6 * z[:, 3]
        + 1.9 * z[:, 5]
        - 0.78 * (z[:, 3] - 0.6) ** 2
        - 0.8 * (z[:, 5] - 0.15) ** 2
        - 0.82 * (s[:, 55] + 0.1) ** 2
        - 0.0015 * (z[:, 7]) ** 2
        - 8 * (s[:, 6] - 0.39) ** 2
        + 9 * np.minimum(1.28, z[:, 17])
        - 7 * abs(dx - 0.11)
        - 6 * abs(z[:, 16] - 0.16)
    )
    return v, 0.08 * h - 0.32 * np.abs(z[:, 11] - 1.2)


def pull(s, z, f, h, air, i):
    v, _r = tuck(s, z, f, h, air, i)
    return v - 5 * abs(s[:, 25] - z[:, 15] - 0.12) - 5 * abs(
        s[:, 6] - 0.36
    ), 0.22 * h - 0.23 * air - 0.16 * abs(z[:, 11] - 1.22)


def rise(s, z, f, h, air, i):
    gap = s[:, 25] - z[:, 0]
    dx = s[:, 25] - z[:, 15]
    feet = np.minimum(f[:, 1], f[:, 4]).clip(0, 150) / 150
    v = (
        16 * np.minimum(2.15, z[:, 2])
        - 13 * abs(gap)
        - 12 * abs(dx - 0.06)
        - 6 * abs(z[:, 16] - 0.115)
        - 4 * abs(s[:, 6] - 0.16)
        - 2 * abs(s[:, 8])
        - 0.5 * s[:, 55] ** 2
        - 0.8 * (z[:, 3] - 0.28) ** 2
        - 0.54 * (z[:, 5] - 0.7) ** 2
        - 0.0018 * z[:, 7] ** 2
        - 4 * abs(z[:, 17] - 1.22)
    )
    return v, 0.22 * feet - 0.16 * air - 0.25 * abs(gap)


def stand(s, z, f, h, air, i):
    gap = s[:, 25] - z[:, 0]
    dx = s[:, 25] - z[:, 15]
    feet = np.minimum(f[:, 1], f[:, 4]).clip(0, 130) / 130
    err = (
        abs(s[:, 6]) * 5
        + abs(s[:, 8]) * 1.7
        + abs(s[:, 14]) * 1.3
        + abs(s[:, 15]) * 1.2
        + abs(s[:, 16] - 0.32) * 0.8
        + 0.7 * abs(s[:, 9] + 0.35)
        + 0.6 * abs(s[:, 10] - 0.45)
    )
    v = (
        -13 * abs(z[:, 2] - 2.13)
        - 16 * abs(gap)
        - 8 * abs(dx - 0.015)
        - 9 * abs(z[:, 16] - 0.13)
        - err
        - 0.8 * s[:, 55] ** 2
        - 0.95 * (z[:, 3]) ** 2
        - 0.9 * (z[:, 5]) ** 2
        - 0.002 * z[:, 7] ** 2
        - 6 * abs(z[:, 17] - 1.22)
    )
    return v, 0.18 * feet - 0.17 * air - 0.15 * abs(gap) - 0.01 * err


def calm(s, z, f, h, air, i):
    v, r = rise(s, z, f, h, air, i)
    feet = np.minimum(f[:, 1], f[:, 4])
    return v, r + 0.4 * (feet > 35) - 0.65 * (z[:, 17] > 1.255) - 0.4 * (
        feet < 10
    ) - 0.12 * abs(z[:, 5]) - 0.00045 * np.maximum(0, feet - 510)


def smooth(s, z, f, h, air, i):
    v, r = stand(s, z, f, h, air, i)
    feet = np.minimum(f[:, 1], f[:, 4])
    return v - 4 * abs(s[:, 16] - 0.5) - 4 * abs(s[:, 15]) - 3 * abs(
        s[:, 14] + 0.055
    ) - 4 * abs(s[:, 1] - s[:, 25] + 0.04), r + 0.16 * (feet > 35) - 0.32 * (
        z[:, 17] > 1.255
    ) - 0.2 * (feet < 10) - 0.031 * abs(z[:, 5]) - 0.00035 * np.maximum(0, feet - 500)


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    learn([], "brace", 10, 310, load, 88, start=0.44)
    learn(stages[:1], "palms", 15, 430, press, 44, start=0.4)
    learn(stages[:1], "grip", 15, 255, grip, 11, 0.00048, 0.145, "palms")
    learn(stages[:2], "pull", 18, 340, pull, 63, start=0.4)
    learn(stages[:3], "rise", 17, 325, rise, 53, start=0.29)
    learn(stages[:3], "calm", 17, 300, calm, 32, 0.0006, 0.19, "rise")
    learn(stages[:4], "smooth", 32, 390, smooth, 42, 0.0014, 0.43)
