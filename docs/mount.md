# Getting onto the ball

[Watch the continuous run](../media/mount-full.mp4) · [Slow replay](../media/mount-short.mp4) · [Source](../ball_lab/mount.py)

The old demo began on the sphere. This one begins at rest in a deep squat on the floor with the ball behind the robot. A backward jump gives the knees room to tuck. The upper body remains locked. There is no hand-assisted climb or approach from standing.

## Reproduce the result

Use Python 3.12 and MuJoCo 3.11.0 in the main project environment.

~~~sh
python -m pip install -r requirements.txt
python -m ball_lab.mount balance catch_0825
python -m ball_lab.mount --offset-mm 5
python -m ball_lab.mount_audit
python -m unittest discover -s tests
~~~

The first command after installation compares two controllers following the same jump. The audit writes two CSV files to runs/. Positive offsets bring the ball closer. For video, install Pillow and imageio-ffmpeg and run python -m ball_lab.mount_film. This regenerates both clips in media/. The short cut plays the first six seconds and replays the first two seconds at one fifth speed.

## Where to look in the code

1. [Ground pose and joint targets](../ball_lab/vault.py) place the soles at floor height and the free ball at x = −0.79 m. The initial pelvis height is 0.585 m. Both bodies start with zero velocity. The stance is initialized in a squat.
2. [Trajectory search](../training/vault.py) uses cross-entropy search on native MuJoCo rollouts. It optimizes a takeoff spline, fits a landing and rise, then refines the braking motion. The final plan contains 790 joint target samples at 500 Hz. Servo targets can exceed joint limits. MuJoCo enforces the original torque caps and soft joint limits. The recorded motion briefly exceeds a soft joint bound by about 0.020 rad.
3. [PPO fine-tuning](../training/ppo.py) starts training episodes at the simulated handoff state, including the moving ball. It perturbs horizontal base velocity and rewards staying upright with low horizontal speed. The actor uses simulator state including ball velocity. The first 1.58 s use a fixed time schedule. Only the subsequent balancing phase is learned with PPO.
4. [Continuous evaluation](../ball_lab/mount.py) starts from the floor in the full model. It sends joint targets and advances physics without resetting at contact or handoff. The stored q and v in mount.npz are for training and regression tests only. The PPO actor updates at 50 Hz. [Contact audit](../ball_lab/mount_audit.py) reconstructs geometric contacts at 500 Hz, without inferring force from them.

| Time | Event |
|---|---|
| 0.168 s | Last sampled foot contact with the floor |
| 0.736 s | Right foot touches the ball |
| 0.740 s | Both feet touch the ball |
| 1.58 s | Upright, PPO takes over with the ball moving at about 0.38 m/s |
| 31.58 s | End of the 30 s balance test |

There is a brief second flight during extension. Contact is intermittent. The original balance actor crossed the height limit 0.80 s after handoff. The selected actor reached the cap with peak tilt 5.52° and maximum horizontal offset error 5.46 cm. The ball moved about 2.59 m backward overall. Mean horizontal ball speed over the last five seconds was 0.055 m/s.

## Selection and failures

[Six of twenty checkpoints](../results/mount-checkpoints.csv) reached the cap on the nominal start. We selected iteration 825 for its low final speed among these six. This same start was used in development. [Seven of eleven tested offsets](../results/mount-offsets.csv) reached the cap. Moving the ball 5 mm closer caused failure before handoff. These are deterministic sensitivity tests, with no estimate of real-world success. The actor needs accurate state and the launch is sensitive to geometry, solver and initial pose. The model is for simulation only.

[Every 2 ms contact sample](../results/mount-contacts.csv) · [GPU training log](../results/catch.log.txt)

## Rebuild

Run from the repository root. The search writes runs/mount.npz. Compare the result with weights/mount.npz before substituting it in a separate checkout. The supplied policy was fine-tuned with the packaged state. For the GPU setup see [training](training.md).

~~~sh
python -m training.vault
python -m training.ppo catch --resume weights/ppo_0500.pt --until 1000
python -m training.export runs/catch_0825.pt my_catch
python -m ball_lab.mount my_catch
~~~

The selected checkpoint adds 325 updates of 1,024 worlds × 32 steps, or 10,649,600 transitions, to the base model. The launch search is separate. Retraining may select a different checkpoint. Offsets and video use the supplied actor.
