# A hand-assisted mount on a rolling sphere

![A3 getting onto a rolling ball](../media/previews/climb.gif)

[All 10 simulations](videos.md) · [Download 17 s edit](../media/climb.mp4?raw=true) · [Continuous trial](../media/climb-full.mp4?raw=true) · [Inference and audit](../ball_lab/climb.py) · [PPO curriculum](../training/climb.py)

The question was whether the simulated A3 Ultra could start on the floor, put weight on its hands, bring its feet onto a free ball and stand. One fixed initialization worked. The robot still uses a dynamic push and loses contact during the transfer. A continuous supported climb remains unsolved.

## Repeat the test

From the repository root, use a clean Python environment with the CPU requirements in the README.

```bash
python -m ball_lab.climb
python -m pip install Pillow==13.0.0 imageio-ffmpeg==0.8.2
python -m ball_lab.climb_film
python -m ball_lab.climb_film --full
```

The first command runs nine starts and writes the nominal trajectory and contact CSV under runs/. Film commands overwrite the corresponding MP4 in media/. Set BALL_FONT to a TrueType path if needed. The edit shows four seconds in real time, the first two seconds at one fifth speed from another angle, then the final three seconds. The full video follows one continuous simulation at 25 fps.

## What runs

* Initial state is a prepared crouch at rest, facing a 35 kg sphere of radius 0.60 m. Its center starts 0.83 m ahead of the pelvis. The hands begin near the top. There is no walking approach.
* Native MuJoCo 3.11 runs at 500 Hz with a new command every 20 ms. The A3 model restores waist pitch and both shoulder pitch and elbow joints. Wrists have fixed orientations. The ball is a free body throughout.
* Five small PPO actors map 23 state features to eight mirrored action channels driving 17 position actuators. A clock selects the actor and action scaling. The controller uses simulator state, including ball position and velocity. There is no trajectory optimizer, root motion command, scripted contact impulse or state reset between actors.
* The final actor is an existing 12-output PPO balance checkpoint. It receives the leg and base state, relative ball position, ball velocity and previous action. Upper-body targets return to neutral. The controller is a timed composition of policies. It has no learned transition detector.

| Time (s) | Actor | Training objective |
|---|---|---|
| 0–0.10 | brace | Prepare the push from the floor |
| 0.10–0.38 | grip | Load the hands while lifting the torso |
| 0.38–0.74 | pull | Tuck the legs and move the feet toward the ball |
| 0.74–1.08 | calm | Transfer weight into a crouch |
| 1.08–1.72 | smooth | Extend the legs while limiting impact |
| 1.72–31.72 | hold_0775 | Stay upright as the sphere rolls |

To train the five new actors on CPU, run **python -m training.climb** and then **python -m ball_lab.climb --folder runs**. The first command replaces same-named training files in runs/. Each stage replays its predecessors to generate its starting state. Training uses 39 noisy rollouts plus one deterministic checkpoint selector. Earlier actors can be cut short. Training scores include local touch sensors that also respond to self-contact. The separate evaluation discards self-contact. Checkpoint selection uses the nominal start, so this is an in-sample demonstration. Numerical differences across systems or new training runs can change the outcome.

## What the physics audit found

The evaluator repeats the same commands with individual MuJoCo steps, checks the positions against the rollout, and sums normal forces by contact pair at 2 ms intervals. AIR means less than 3 N of external support. The other category includes elbow contact. These are solver forces, with no hardware validation.

* Both hands exceeded 10 N each for 0.266 s in total. There was a 0.182 s unsupported interval from 0.422 to 0.604 s. The elbows then contacted the ball. Foot contact above 10 N began at 0.714 s.
* The earlier rise produced an 11.38 kN peak at the feet. Rewarding sustained support and reducing action scaling brought this down to 3.53 kN. Large impacts remain, including a 7.56 kN combined elbow contact. Short bounces continued through 2.088 s.
* The nominal rollout completed 30 s after the balance handoff. The ball moved about 3.1 m sideways. Staying upright does not imply holding position.
* At each 50 Hz tick during the balance phase, the test stops if pelvis height drops below 2.02 m, absolute pelvis quaternion y exceeds 0.26 or horizontal pelvis-to-ball distance exceeds 0.31 m. Failure time is the first detected violation after handoff.

| Initial ball offset along x (mm) | Passed | End time (s) |
|---|---|---|
| 0 | Yes | 31.72 |
| −10, −5, −2, −1, +1, +2, +5, +10 | No, all eight | 1.74 |

These nine selected starts measure sensitivity. They do not estimate a population success rate. Replacing clock switches with feedback, randomizing starts and training against unsupported intervals are open problems. Simulation only.
