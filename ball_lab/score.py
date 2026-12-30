"""Measure actual foot clearances, independent of the commanded trajectory."""

import csv
import itertools
import sys

import mujoco as mj
import numpy as np
import torch

from .reference import reference
from .runner import MODEL, run


def gaps(model, trace):
    ids = [
        [model.geom(f"{side}_foot{i}_collision").id for i in range(1, 14)]
        for side in ["left", "right"]
    ]
    data = mj.MjData(model)
    values = []
    for q in trace:
        data.qpos[:] = q
        mj.mj_forward(model, data)
        values.append(
            np.linalg.norm(data.geom_xpos[ids] - q[19:22], axis=2).min(1) - 0.615
        )
    return np.array(values)


def measure(model, name):
    trace = []
    row = run(name, model=model, trace=trace)
    gap = gaps(model, trace)
    target = reference(torch.arange(len(trace), dtype=torch.float32))[1].numpy()
    events = []
    for side, leg in enumerate(gap.T):
        times = np.where(leg > 0.01)[0]
        events.extend(
            (z[0], side)
            for z in np.split(times, np.where(np.diff(times) > 1)[0] + 1)
            if len(z) >= 2
        )
    sides = [s for t, s in sorted(events)]
    return dict(
        **row,
        left=sides.count(0),
        right=sides.count(1),
        switches=sum(a != b for a, b in itertools.pairwise(sides)),
        rmse_mm=round(float(np.sqrt(((gap - target) ** 2).mean()) * 1000), 3),
    )


if __name__ == "__main__":
    m = mj.MjModel.from_xml_path(str(MODEL))
    writer = None
    for name in sys.argv[1:]:
        row = measure(m, name)
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(row), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)
