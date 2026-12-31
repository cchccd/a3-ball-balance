"""A hand-assisted dynamic mount. All learned actions run in continuous physics."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco.rollout import rollout

from ball_lab import MODEL, ROOT


def build():
    tree = ET.parse(MODEL)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(MODEL.parent / "meshes"))
    orig = ET.parse(ROOT / "training/hybrid/original.xml")
    origj = {j.get("name"): j for j in orig.iter("joint")}
    act = root.find("actuator")
    for b in root.iter("body"):
        n = b.get("name").replace("_Link", "_joint")
        if n == "torso_joint":
            n = "waist_pitch_joint"
        if n in (
            "left_shoulder_pitch_joint",
            "right_shoulder_pitch_joint",
            "left_elbow_joint",
            "right_elbow_joint",
            "waist_pitch_joint",
        ):
            j = origj[n]
            j.set("armature", "0.025")
            b.insert(1, j)
            kp, kv = (
                (450, 32)
                if "waist" in n
                else ((270, 20) if "shoulder" in n else (130, 10))
            )
            ET.SubElement(act, "position", joint=n, kp=str(kp), kv=str(kv))
        if "wrist_roll_Link" in b.get("name"):
            b.set("euler", ("-1.570796" if "left" in n else "1.570796") + " 0 0")
        if "wrist_pitch_Link" in b.get("name"):
            b.set("euler", "0 0 " + (".52" if "left" in n else "-.52"))
        if "wrist_yaw_Link" in b.get("name"):
            ET.SubElement(b, "site", name=n[:1] + "palm", pos=".106 0 0", size=".001")
    sens = ET.SubElement(root, "sensor")
    for tag in ["subtreecom", "subtreelinvel", "subtreeangmom"]:
        ET.SubElement(sens, tag, body="pelvis_link")
    for name in ["lpalm", "rpalm"]:
        ET.SubElement(sens, "framepos", objtype="site", objname=name)
    for side in ["left", "right"]:
        ET.SubElement(
            sens, "framepos", objtype="body", objname=side + "_ankle_roll_Link"
        )
    for side in ["left", "right"]:
        for link, offset, r in [
            ("wrist_yaw", ".1 0 0", ".19"),
            ("ankle_roll", ".06 0 -.04", ".19"),
            ("knee", "0 0 -.03", ".14"),
        ]:
            b = root.find(".//body[@name='" + side + "_" + link + "_Link']")
            name = side + link
            ET.SubElement(
                b, "site", name=name, pos=offset, type="sphere", size=r, rgba="0 0 0 0"
            )
            ET.SubElement(sens, "touch", site=name)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


m = build()


def initial(
    k=1.35,
    a=-0.72,
    lean=0.33,
    waist=0.22,
    shoulder=-1.7,
    elbow=1.1,
    dist=0.92,
    roll=0.02,
):
    d = mj.MjData(m)
    d.qpos[3:7] = [np.cos(lean / 2), 0, np.sin(lean / 2), 0]
    d.qpos[7:12] = [waist, shoulder, elbow, shoulder, elbow]
    d.qpos[12:24] = [
        -lean - k - a,
        roll,
        0,
        k,
        a,
        -roll,
        -lean - k - a,
        -roll,
        0,
        k,
        a,
        roll,
    ]
    d.qpos[24] = dist
    mj.mj_forward(m, d)
    d.qpos[2] += 0.015 - min(
        d.geom(f"{side}_foot{i}_collision").xpos[2]
        for side in ["left", "right"]
        for i in range(1, 14)
    )
    mj.mj_forward(m, d)
    return d


import torch

from ball_lab.jump import read_actor

torch.set_num_threads(1)
from ball_lab.actor import PPO as Hold
from ball_lab.network import POSE, obs

pool = [mj.MjData(m) for _ in range(12)]
d = initial(1.85, -0.88, 0.42, 0.19, -2.76, 1.62, 0.83, 0.135)
s0 = np.r_[0.0, d.qpos, d.qvel]
stages = [("brace", 5), ("grip", 14), ("pull", 18), ("calm", 17), ("smooth", 32)]


def features(s):
    return torch.tensor(
        np.c_[
            s[:, 1] - s[:, 25],
            s[:, 3] - 1,
            s[:, 6] * 2,
            s[:, [8, 9, 10, 13, 14, 15, 16, 17]],
            s[:, [32, 34, 36, 55, 57]] * 0.35,
            s[:, [38, 39, 40, 43, 44, 46, 47]] * 0.09,
        ].clip(-4, 4),
        dtype=torch.float32,
    )


def commands(s, a):
    a = a.clip(-1.6, 1.6)
    q = s[:, 1:32]
    # mirror leg/arm actions
    k = a[:, 0] * 0.39
    hip = q[:, 12] - 0.48 * k + 0.26 * a[:, 1]
    ank = q[:, 16] - 0.35 * k + 0.19 * a[:, 2]
    roll = q[:, 13] + a[:, 3] * 0.145
    yaw = q[:, 14] + a[:, 4] * 0.13
    knee = q[:, 15] + k
    w = q[:, 7] + a[:, 5] * 0.23
    sh = q[:, 8] + a[:, 6] * 0.29
    el = q[:, 9] + a[:, 7] * 0.35
    off = -roll.clip(-0.22, 0.22) * 0.45
    u = np.c_[
        hip,
        roll,
        yaw,
        knee,
        ank,
        off,
        hip,
        -roll,
        -yaw,
        knee,
        ank,
        -off,
        w,
        sh,
        el,
        sh,
        el,
    ]
    low, high = m.jnt_range[m.actuator_trnid[:, 0]].T
    return u.clip(low, high)


def step(s, u, L=10):
    y, z = rollout(
        m,
        pool,
        s,
        np.broadcast_to(u[:, None], (len(u), L, 17)).copy(),
        persistent_pool=True,
    )
    return y[:, -1].copy(), z[:, -1].copy(), z[:, :, 21:].mean(1)


def strong(s, a):
    return commands(s, a * np.array([2.5, 2.1, 1.9, 1, 1, 1.4, 1.5, 1.3]))


def ext(s, a):
    if s[0, 0] >= 1.079:
        return commands(s, a * 0.79)
    u = strong(s, a)
    q = s[:, [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 8, 9, 10, 11, 12]]
    low, high = m.jnt_range[m.actuator_trnid[:, 0]].T
    return np.where(
        s[:, 0:1] < 0.119,
        u,
        (
            q + (u - q) * [2, 1, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1, 1.4, 1.4, 1.4, 1.4, 1.4]
        ).clip(low, high),
    )


def control(model, s, prev):
    q = torch.tensor(np.c_[s[:, 1:8], s[:, 13:32]], dtype=torch.float32)
    v = torch.tensor(np.c_[s[:, 32:38], s[:, 43:61]], dtype=torch.float32)
    p = torch.tensor(POSE)
    prev = model(obs(q, v, prev, p)).clip(-2, 2)
    return np.c_[(p + 0.16 * prev).numpy(), np.zeros((len(s), 5))], prev


@torch.no_grad()
def run(stages, folder=Path("runs")):
    """Compute a PPO training reset by physically replaying earlier actors."""
    s = s0[None].copy()
    for name, T in stages:
        pi = read_actor(folder / (name + ".npz"))
        for i in range(T):
            s, _z, _f = step(s, ext(s, pi(features(s)).numpy()))
    return s


@torch.no_grad()
def evaluate(offset_mm=0, seconds=30, folder=ROOT / "weights/climb", controls=None):
    s = s0[None].copy()
    s[0, 25] += offset_mm * 0.001
    trace = [s[0].copy()]
    hold = Hold("hold_0775")
    prev = torch.zeros(1, 12)
    for name, T in stages + [("balance", int(seconds * 50))]:
        if name != "balance":
            pi = read_actor(folder / (name + ".npz"))
        for i in range(T):
            if name == "balance":
                u, prev = control(hold.model, s, prev)
            else:
                u = ext(s, pi(features(s)).numpy())
            if controls is not None:
                controls.append(u[0].copy())
            y, _ = rollout(
                m, pool, s, np.repeat(u[:, None], 10, axis=1), persistent_pool=True
            )
            s = y[:, -1].copy()
            trace.extend(y[0])
            if name == "balance" and (
                s[0, 3] < 2.02
                or abs(s[0, 6]) > 0.26
                or np.linalg.norm(s[0, 1:3] - s[0, 25:27]) > 0.31
            ):
                return np.array(trace), False
    return np.array(trace), True


def forces(trace, controls):
    """Replay all 2 ms substeps and check exact kinematics before reading contact forces."""
    data = mj.MjData(m)
    result = np.zeros((len(trace), 5))
    force = np.empty(6)
    for i, row in enumerate(trace):
        if i == 0:
            data.qpos[:] = row[1:32]
            data.qvel[:] = row[32:]
        if i % 10 == 0:
            data.qacc_warmstart[:] = 0
        data.ctrl[:] = controls[min(len(controls) - 1, i // 10)]
        if np.max(abs(data.qpos - row[1:32])) > 1e-7:
            raise ValueError(i)
        mj.mj_step(m, data)
        for j, c in enumerate(data.contact):
            a, b = [m.body(m.geom_bodyid[g]).name for g in c.geom]
            if b in ("world", "ball"):
                a, b = b, a
            if a not in ("world", "ball") or b in ("world", "ball"):
                continue
            mj.mj_contactForce(m, data, j, force)
            col = (
                0
                if a == "world"
                else (
                    (1 if b.startswith(("L_", "left")) else 2)
                    if ("wrist" in b or b.startswith(("L_", "R_")))
                    else (3 if "ankle" in b else 4)
                )
            )
            result[i, col] += force[0]
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "weights/climb")
    args = parser.parse_args()
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    for mm in [0, -1, 1, -2, 2, -5, 5, -10, 10]:
        controls = []
        trace, ok = evaluate(mm, controls=controls, folder=args.folder)
        print(
            "offset mm, survived, end time", mm, ok, round(trace[-1, 0], 3), flush=True
        )
        if mm == 0:
            f = forces(trace, controls)
            np.savez(out / "climb_trace.npz", trace=trace, f=f)
            np.savetxt(
                out / "climb_contacts.csv",
                np.c_[trace[:, [0, 1, 2, 3, 25, 26]], f],
                delimiter=",",
                fmt="%.6f",
                header="t,pelvis_x,pelvis_y,pelvis_z,ball_x,ball_y,floor_N,left_hand_N,right_hand_N,feet_ball_N,other_ball_N",
            )
            print(
                "first foot",
                trace[np.flatnonzero(f[:, 3] > 10)[0], 0],
                "lowest pelvis after 2s",
                trace[1000:, 3].min(),
                "both hands >10 N seconds",
                0.002 * np.sum(f[:, 1:3].min(1) > 10),
            )
            print(
                "no support >10 ms",
                [
                    (float(x * 0.002), float(y * 0.002))
                    for x, y in np.flatnonzero(
                        np.diff(np.r_[False, f.sum(1) < 3, False])
                    ).reshape(-1, 2)
                    if y - x > 5
                ][:15],
            )
