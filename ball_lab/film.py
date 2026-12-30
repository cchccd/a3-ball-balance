"""Render paired runs at real time. Requires Pillow and imageio-ffmpeg."""

import argparse
import os

import imageio_ffmpeg as ff
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .runner import MODEL, Experiment, run
from .score import gaps


def render(names, path, seconds):
    m = mj.MjModel.from_xml_path(str(MODEL))
    d = mj.MjData(m)
    traces = []
    for name in names:
        trace = []
        print(run(name, Experiment(seconds=seconds), model=m, trace=trace), flush=True)
        traces.append((trace, gaps(m, trace)))
    cam = mj.MjvCamera()
    cam.distance = 5.1
    cam.azimuth = 123
    cam.elevation = -9
    font = os.environ.get(
        "BALL_FONT",
        "C:/Windows/Fonts/bahnschrift.ttf" if os.name == "nt" else "DejaVuSans.ttf",
    )
    big, mid, small = [ImageFont.truetype(font, n) for n in (32, 22, 18)]
    stream = ff.write_frames(
        path,
        (1280, 800),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    stream.send(None)
    with mj.Renderer(m, height=650, width=640) as r:
        for i in range(1, min(len(t) for t, g in traces), 2):
            frame = Image.new("RGB", (1280, 800), "#0b1921")
            draw = ImageDraw.Draw(frame)
            for j, (trace, gap) in enumerate(traces):
                q = trace[i]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                cam.lookat[:] = [q[19], q[20], 1.5]
                r.update_scene(d, camera=cam)
                x = j * 640
                frame.paste(Image.fromarray(r.render()), (x, 82))
                color = ["#ffb687", "#78ead1"][j]
                draw.text(
                    (x + 26, 10),
                    [
                        "01   /   Gentle reference",
                        "02   /   Stronger lift + support reward",
                    ][j],
                    font=big,
                    fill=color,
                )
                draw.text(
                    (x + 27, 50),
                    f"A3 ULTRA    /    MUJOCO    /    PPO     +     1.4 Hz      {names[j]}",
                    font=small,
                    fill="white",
                )
                for k in range(2):
                    u = x + 28 + k * 156
                    draw.text(
                        (u, 744),
                        "LR"[k] + f"   {max(0, gap[i, k] * 1000):.0f} mm",
                        font=mid,
                        fill="white",
                    )
                    draw.rectangle((u, 776, u + 122, 781), fill="#344750")
                    draw.rectangle(
                        (u, 776, u + min(122, max(0, gap[i, k] * 1200)), 781),
                        fill=color,
                    )
                draw.text(
                    (x + 345, 750),
                    f"X   {q[19] - 0.04:+.2f} m     {(i + 1) * 0.02:.2f} s",
                    font=mid,
                    fill="white",
                )
            draw.line((639, 0, 639, 800), fill="#304752", width=2)
            stream.send(frame.tobytes())
            if i == 101:
                frame.save(path + ".png")
    stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--out", default="comparison.mp4")
    a = parser.parse_args()
    render(["track_0650", "lift_0650"], a.out, a.seconds)
