"""Measure initial placement sensitivity and compare all hold checkpoints."""

import csv
from pathlib import Path

from ball_lab import WEIGHTS
from ball_lab.jump import MODEL, metrics, mj, run
from ball_lab.mount_audit import contact_rows


def main():
    Path("runs").mkdir(exist_ok=True)
    m = mj.MjModel.from_xml_path(str(MODEL))
    for filename, batch in [
        (
            "jump-offsets",
            [("balance", 0)]
            + [("hold_0725", mm) for mm in [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20]],
        ),
        ("jump-selection", [(p.stem, 0) for p in sorted(WEIGHTS.glob("hold_*.npz"))]),
    ]:
        if filename == "jump-selection" and len(batch) < 2:
            continue
        with open("runs/" + filename + ".csv", "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "policy",
                    "offset_mm",
                    "stop",
                    "seconds",
                    "ball_x",
                    "ball_y",
                    "tail_speed",
                    "peak_offset",
                    "peak_tilt",
                ]
            )
            for name, mm in batch:
                t, reason = run(name, dist=-0.88 + mm / 1000, model=m)
                out.writerow([name, mm, reason, *metrics(t)])
                f.flush()
                if name == "hold_0725" and mm == 0 and filename == "jump-offsets":
                    with open("runs/jump-contacts.csv", "w", newline="") as log:
                        writer = csv.writer(log)
                        writer.writerow(
                            [
                                "seconds",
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
                        writer.writerows(contact_rows(m, t))


if __name__ == "__main__":
    main()
