"""Contact and offset checks for the uncut MuJoCo rollout."""

import csv
from pathlib import Path

import mujoco as mj
import numpy as np

from . import MODEL
from .mount import metrics, run


def contact_rows(model, trace):
    d = mj.MjData(model)
    floor = model.geom("floor").id
    ball = model.geom("sphere").id
    feet = {
        model.geom(f"{side}_foot{i}_collision").id: k
        for k, side in enumerate(["left", "right"])
        for i in range(1, 14)
    }
    for r in trace:
        d.qpos[:] = r[1:27]
        d.qvel[:] = r[27:]
        mj.mj_forward(model, d)
        flags = [0, 0, 0, 0]
        for c in d.contact:
            if c.dist > 0:
                continue
            for a, b in (c.geom, c.geom[::-1]):
                if a in feet and b in (floor, ball):
                    flags[feet[a] + 2 * int(b == ball)] = 1
        yield [round(r[0], 3), *flags, *np.round(r[[1, 2, 3, 20, 21, 45, 46]], 6)]


def audit(out):
    model = mj.MjModel.from_xml_path(str(MODEL))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "mount-offsets.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "actor",
                "initial_ball_x_delta_mm",
                "stop",
                "hold_s",
                "final_ball_x",
                "final_ball_y",
                "tail_speed_m_s",
                "max_xy_error_m",
                "peak_tilt_deg",
            ]
        )
        for name, mm in [("balance", 0)] + [
            ("catch_0825", mm) for mm in (-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20)
        ]:
            trace, reason = run(name, dist=-0.79 + mm / 1000, model=model)
            writer.writerow([name, mm, reason, *metrics(trace)])
            if name == "catch_0825" and mm == 0:
                with (out / "mount-contacts.csv").open("w", newline="") as log:
                    rows = csv.writer(log)
                    rows.writerow(
                        [
                            "time_s",
                            "left_floor",
                            "right_floor",
                            "left_ball",
                            "right_ball",
                            "pelvis_x",
                            "pelvis_y",
                            "pelvis_z",
                            "ball_x",
                            "ball_y",
                            "ball_vx",
                            "ball_vy",
                        ]
                    )
                    rows.writerows(contact_rows(model, trace))


if __name__ == "__main__":
    audit(Path("runs"))
