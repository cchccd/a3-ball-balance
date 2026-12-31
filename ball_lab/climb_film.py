"""Render the full experiment or the short contact replay."""

import os
import sys

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .climb import ROOT, m, mj


def render(full):
    with np.load(ROOT / "runs/climb_trace.npz") as data:
        trace = data["trace"]
        f = data["f"]
    cam = mj.MjvCamera()
    cam.elevation = -7
    d = mj.MjData(m)
    fonts = [
        ImageFont.truetype(
            os.getenv(
                "BALL_FONT",
                "C:/Windows/Fonts/bahnschrift.ttf"
                if os.name == "nt"
                else "DejaVuSans.ttf",
            ),
            k,
        )
        for k in (35, 23, 19)
    ]
    name = "climb-full" if full else "climb"
    frames = (
        [(k, 1) for k in range(0, len(trace), 20)]
        if full
        else (
            [(k, 1) for k in range(0, 2000, 20)]
            + [(k, 0.2) for k in range(0, 1000, 4)]
            + [(k, 1) for k in range(len(trace) - 1501, len(trace), 20)]
        )
    )
    stream = ff.write_frames(
        str(ROOT / "media" / (name + ".mp4")),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    stream.send(None)
    with mj.Renderer(m, 720, 1280) as renderer:
        for i, speed in frames:
            row = trace[i]
            d.qpos[:] = row[1:32]
            mj.mj_forward(m, d)
            cam.azimuth = 73 if speed == 1 else 112
            cam.distance = 5.42
            cam.lookat[:] = [row[25] - 0.31 * max(0, 1 - row[0]), row[26], 1.46]
            renderer.update_scene(d, camera=cam)
            im = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(im, "RGBA")
            accent = "#8fefdc"
            draw.rectangle((0, 0, 1280, 74), fill=(9, 24, 32, 238))
            draw.text(
                (32, 15),
                "A3 Ultra   /   Hand-assisted mount",
                font=fonts[0],
                fill="white",
            )
            draw.text(
                (1240, 35),
                f"MUJOCO    /    PPO      {speed:g}x     {row[0]:05.2f} s",
                anchor="rm",
                fill=accent,
                font=fonts[1],
            )
            draw.rectangle((0, 653, 1280, 720), fill=(9, 24, 32, 238))
            vals = f[i]
            for j, (label, val) in enumerate(
                zip(
                    ["FLOOR", "HANDS", "FEET ON BALL", "OTHER", "AIR"],
                    [
                        vals[0],
                        sum(vals[1:3]),
                        vals[3],
                        vals[4],
                        10 if sum(vals) < 3 else 0,
                    ],
                )
            ):
                x = [36, 206, 380, 638, 806][j]
                col = (accent if j != 4 else "#ffc277") if val >= 3 else "#83929a"
                draw.ellipse((x, 680, x + 11, 691), fill=col)
                draw.text((x + 23, 685), label, font=fonts[2], fill=col, anchor="lm")
            draw.text(
                (1240, 685),
                "CONTACT REPLAY" if speed < 1 else "SIMULATION",
                anchor="rm",
                font=fonts[2],
                fill="white",
            )
            if not full and speed < 1 and i in (0, 160, 360, 600, 980):
                im.resize((640, 360)).save(ROOT / "runs" / f"frame{i}.jpg")
            stream.send(np.asarray(im).tobytes())
    stream.close()


if __name__ == "__main__":
    render("--full" in sys.argv)
