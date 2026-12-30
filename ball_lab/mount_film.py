"""Render the continuous test and a short cut with an explicit slow replay."""

import argparse
import os

import imageio_ffmpeg as ff
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from . import ROOT
from .mount import MODEL, run


def render(ppo=False):
    from .jump import run as jump

    prefix = "jump" if ppo else "mount"
    liftoff, touch, handoff = (72, 338, 610) if ppo else (85, 368, 790)
    (ROOT / "runs").mkdir(exist_ok=True)
    m = mj.MjModel.from_xml_path(str(MODEL))
    trace, stop = jump(model=m) if ppo else run("catch_0825", model=m)
    if stop != "horizon":
        raise RuntimeError(stop)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.distance = 5.45
    cam.azimuth = 106
    cam.elevation = -8
    font = os.environ.get(
        "BALL_FONT",
        "C:/Windows/Fonts/bahnschrift.ttf" if os.name == "nt" else "DejaVuSans.ttf",
    )
    large, medium, small = [ImageFont.truetype(font, n) for n in (42, 26, 21)]

    def write(name, frames):
        stream = ff.write_frames(
            str(ROOT / "media" / name),
            (1280, 720),
            fps=50,
            codec="libx264",
            quality=8,
            output_params=["-preset", "veryfast", "-movflags", "+faststart"],
        )
        stream.send(None)
        try:
            for i, slow in frames:
                q = trace[i, 1:27]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                cam.lookat[:] = (
                    [q[19] + 0.43 * max(0, 1 - i / 650), q[20], 1.46]
                    if ppo
                    else [-0.53 + max(-5, min(0, q[19] + 1.065)), q[20], 1.49]
                )
                renderer.update_scene(d, camera=cam)
                im = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(im, "RGBA")
                draw.rectangle((0, 0, 1280, 98), fill=(9, 23, 31, 230))
                draw.rectangle((0, 652, 1280, 720), fill=(9, 23, 31, 230))
                accent = "#7cebd5"
                draw.text(
                    (36, 10),
                    "Learning to jump onto a rolling ball"
                    if ppo
                    else "From the floor to a rolling ball",
                    font=large,
                    fill="white",
                )
                draw.text(
                    (38, 61),
                    "A3 ULTRA     /     MUJOCO     /     SIMULATION",
                    font=small,
                    fill=accent,
                )
                draw.text(
                    (1242, 21),
                    "0.20x   REPLAY" if slow else "1.00x   REAL TIME",
                    anchor="ra",
                    font=medium,
                    fill=accent,
                )
                draw.text(
                    (1242, 57),
                    f"{i / 500:05.2f} s",
                    anchor="ra",
                    font=medium,
                    fill="white",
                )
                stage = (
                    "GROUND"
                    if i < liftoff
                    else "FLIGHT"
                    if i < touch
                    else "LANDING + RISE"
                    if i < handoff
                    else "BALANCE"
                )
                draw.text((38, 672), stage, font=medium, fill=accent)
                draw.text(
                    (404, 672),
                    (
                        "PPO    /    "
                        + (
                            "TAKEOFF"
                            if i < 210
                            else "LAND + RISE"
                            if i < 610
                            else "BALANCE"
                        )
                        + "    /    50 Hz"
                    )
                    if ppo
                    else (
                        "OPTIMIZED JOINT TARGETS"
                        if i < handoff
                        else "PPO    /    50 Hz"
                    ),
                    font=medium,
                    fill="white",
                )
                draw.text(
                    (1242, 672),
                    f"PELVIS     {q[2]:.2f} m",
                    font=medium,
                    anchor="ra",
                    fill="white",
                )
                if i in (0, 250, 400, 1000) and not slow:
                    im.save(ROOT / "runs" / f"{prefix}_frame{i}.jpg", quality=94)
                stream.send(im.tobytes())
        finally:
            stream.close()

    with mj.Renderer(m, height=720, width=1280) as renderer:
        write(
            prefix + "-short.mp4",
            [(i, False) for i in range(0, 3000, 10)]
            + [(i, True) for i in range(0, 1000, 2)],
        )
        write(prefix + "-full.mp4", [(i, False) for i in range(0, len(trace), 10)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppo", action="store_true")
    render(parser.parse_args().ppo)
