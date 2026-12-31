# A3 Ultra Ball Balance

## Can A3 get onto the ball using its hands?

[Download 17 s replay](media/climb.mp4?raw=true) | [Download continuous test](media/climb-full.mp4?raw=true) | [Results and instructions](docs/climb.md) | [PPO training](training/climb.py)

From a floor crouch, A3 presses on the ball, tucks its legs, stands and balances for 30 seconds in one nominal simulation. Six PPO actors run in sequence. The transfer includes 182 ms without support. All eight small ball-position perturbations failed.

![A3 getting onto a rolling ball](media/previews/climb.gif)

[Watch all 10 simulations](docs/videos.md)

## Can PPO learn the jump too?

[16 s video with slow replay](media/jump-short.mp4) · [Uncut test](media/jump-full.mp4) · [Training and results](docs/jump.md) · [Controller](ball_lab/jump.py)

A3 jumps backward from a floor squat, lands on a freely rolling sphere and balances for 30 seconds. Three PPO networks output the actions at 50 Hz. A timer switches networks at 0.42 and 1.22 seconds. No jump trajectory is loaded. Nine of eleven tested starting offsets reached the time limit.

[![A3 in the air during the PPO jump](media/jump-air.jpg)](media/jump-short.mp4)

Run **python -m ball_lab.jump** after installing the CPU requirements below. Try **python -m ball_lab.jump --offset-mm -10** to reproduce a failure.

## Earlier experiment · Optimized takeoff

[16 s clip with slow replay](media/mount-short.mp4) · [Uncut run](media/mount-full.mp4) · [How it works](docs/mount.md) · [Run the controller](ball_lab/mount.py)

A3 starts in a deep squat on the floor, jumps backward onto a free sphere and stands up. Optimized joint targets handle the first 1.58 s. A PPO controller trained on the moving landing state then balances for 30 s. The ball keeps rolling. Seven of eleven tested starting offsets reached the time limit.

[![A3 in flight before first foot contact](media/mount-air.jpg)](media/mount-short.mp4)

Run **python -m ball_lab.mount** after installing the CPU requirements below.

## Starting on the ball

**Can a humanoid take alternating steps on a ball that rolls under its feet?** Two policies start from the same balance checkpoint. The first learns to glide. The second gets a larger knee bend and a bonus for keeping the other foot close to the ball.

[Watch the 12 s comparison](media/footwork.mp4) · [Sensor failures](media/PPO-sensor-test.mp4) · [Separate hybrid dismount](media/A3-Dismount-20s.mp4) · [中文说明](docs/zh.md)

![Two MuJoCo runs with measured foot clearance in millimeters](media/footwork.mp4.png)

## Run a policy on CPU

Use Python 3.12 in a fresh virtual environment. Run from the repository root. The checkpoint, XML and meshes are included. Omit --live for headless evaluation.

~~~sh
python -m pip install -r requirements.txt
python -m ball_lab run --policy lift_0650 --live
python -m ball_lab.score track_0650 lift_0650 lift_0700
python -m unittest discover -s tests
~~~

## Experiment 1 · When balance looks like walking

Each row is one deterministic start in native MuJoCo 3.11. A lift is an interval of at least two consecutive 50 Hz samples with more than 10 mm clearance under the nearest foot collider. Switches count changes of side between successive lift events. Rapid taps also count.

| Policy | Seconds | Ball X / Y (m) | L / R lifts | Switches | Peak tilt |
|---|---:|---:|---:|---:|---:|
| balance | 30 | 2.21 / +0.20 | 2 / 1 | 1 | 3.7° |
| step | 30 | 1.39 / +0.31 | 48 / 124 | 95 | 6.4° |
| track_0650 | 30 | 2.50 / +0.12 | 1 / 0 | 0 | 3.8° |
| lift_0650 | 30 | 2.11 / −0.26 | 42 / 42 | 83 | 13.2° |
| lift_0700 | 30 | 2.12 / −0.24 | 42 / 42 | 83 | 11.4° |

The 1.4 Hz reference sets the cadence in track and lift. PPO supplies joint corrections. The lift branch scales the reference by 2.6 and rewards swing clearance with the opposite foot near the surface. Both changes were made together. The clip compares iteration 650 of each branch. The stronger motion overshoots the 31 mm clearance target and increases tilt. [All measured checkpoints](results/tracking.csv) include early falls, tracking error and lateral drift. The video runs at real time and shows the first 12 seconds.

## Experiment 2 · How late is too late?

Open **Explorer.html** locally to inspect the [207 recorded trials](results/sweep.csv). Choose a policy and noise level. No server required.

~~~sh
python -m ball_lab run --policy step --delay-ms 40
python -m ball_lab run --policy step --delay-ms 40 --predict
python -m ball_lab run --policy step --mask position
python -m ball_lab run --policy lift_0650 --kick 0.02
python -m ball_lab sweep --out my.csv
python -m ball_lab.report my.csv my.html
~~~

At 40 ms delay, step reached its offset limit at 3.44 s. Extrapolating the delayed pelvis-to-ball offset using the relative velocity at sampling time extended the run to the 30 s cap. Ball travel was only 0.24 m, compared with 1.39 m at zero delay. With 2 mm independent Gaussian position noise per axis, median survival across five paired seeds rose from 6.50 to 10.38 s. At 100 ms it fell from 2.44 to 1.78 s. Prediction can hurt.

Both relative XY and ball velocity are delayed. The first sample is held until the buffer fills. Prediction uses the actual age of that sample. The position mask freezes the offset at its initial value. The velocity mask zeros all six ball velocities. The kick adds forward pelvis velocity in m/s at 5 s. Policies stay frozen throughout. These are input sensitivity tests on one start.

## Rebuild and inspect

- [Training guide](docs/training.md) covers GPU PPO, the analytic motion reference, export and video rendering.
- [Original hybrid controller](training/hybrid/README.md) uses a separate MuJoCo 4.2 environment. Its scheduled offsets and optimized dismount are specific to that trajectory. The PPO policies have no dismount skill.
- [Sensor model](ball_lab/sensor.py) changes observations only. [Runner](ball_lab/runner.py) advances the free sphere and robot, checking height, tilt, yaw quaternion component and horizontal offset every 20 ms. Time to first limit can precede a visible fall.

## Scope and credits

Simulation only. The original stepping tests start on a 1.2 m diameter, 35 kg unpowered sphere. The vault starts on the floor. The hand-assisted experiment restores five upper-body joints. Earlier experiments lock the upper body. Twelve leg joints use position servos. Policies receive privileged simulator state. The reference is procedural, with no motion capture or MimicNow weights. No physical robot evaluation or camera-based ball tracking has been demonstrated.

Inspired by AGIBOT X2. Adapted from [AGIBOT A3 Ultra T3.0](https://github.com/AgibotTech/A3-A3U-robot-model/tree/4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77) with fixed upper joints, modified actuation and collision geometry, floor, sphere and cameras. [MulanPSL-2.0](LICENSE). Videos are original simulation renders.
