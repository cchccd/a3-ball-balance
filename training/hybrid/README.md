# A3 Ultra on a free ball

Can a biped keep stepping when its own feet move the ground? This is a single-start MuJoCo experiment with a hybrid controller. It starts on a freely rolling, unpowered 1.2 m sphere weighing 35 kg. The upper body is locked and 12 leg joints are actuated. No robot hardware was used.

## Try the experiment

Tested with Python 3.12 on Windows. From training/hybrid, in a fresh environment, run

~~~sh
python -m pip install -r requirements.txt

python run.py
python ablate.py
python checkjump.py
python contacts.py
~~~

Use python run.py --live to watch the stepping controller. The dismount is computed separately by checkjump.py using jump.npy. Rendering with python dismount.py uses Pillow 13.0.0, imageio-ffmpeg 0.8.2 and the Windows Bahnschrift font. The movie is written to the parent directory.

## What the clips show

The stepping controller runs at 50 Hz with 10 MuJoCo integration steps per update (500 Hz). A 1.6 Hz gait cycle commands two alternating swings per cycle. The controller reads simulator state and combines linear feedback, a 13–32–6 tanh neural network, and 300 time-indexed offsets. Each offset lasts 100 ms. The neural term has a gain of 0.10. There is no online candidate search during this rollout.

The 20 s cut switches from stepping to a separately optimized joint target sequence at 17.6 s. Last foot contact with the ball was at 18.052 s. First ground contact was at 18.732 s. The robot stood at the end. This is a timed maneuver from one specific state.

The separate 30 s run moved the ball 1.164 m forward. Peak pelvis tilt fell from 7.71° in the MPC baseline to 4.71°. Joint acceleration RMS fell from 25.36 to 22.02 rad/s². Base linear acceleration RMS rose from 1.37 to 1.40 m/s². Run python metrics.py after run.py. The ref file is an intermediate linear controller with optimized offsets.

## Where it fails

Disabling the neural term, timed offsets or linear feedback, one at a time and without retraining, triggered the 2.13 m pelvis-height cutoff after 3.56 s, 1.48 s and 3.32 s respectively. The full run reached 30 s. Adding just 0.005 m/s to forward base velocity at 5 s triggered the cutoff at 8.46 s. The height cutoff applies only to stepping. Small numerical differences may change the outcome on other systems. The main open question is how to learn recovery without depending on this exact schedule.

## Rebuild in a separate copy

1. build.py adapts the upstream model, then ball.py builds free.xml. The supplied XML and weights are enough for evaluation.
2. python roll.py .25 30 runs the MPC teacher. It searches 64 corrections at 10 Hz, looking ahead 0.96 s. The original teacher data are included in roll0.25.npz.
3. search.py and train2.py use cross-entropy search to learn feedback gains. This run uses g40 and h23. distill.py fits the neural prior on 300 teacher samples with PyTorch 2.14.1+cu130 on an RTX 4070 SUPER.
4. learn.py optimizes offsets with six branches of 22 candidates, each scored over 0.8 s. Then run run.py. The rollout search uses CPU MuJoCo. The first-stage jump search is jump.py. Save its jump.npy as first.npy before running refine.py for the final landing.
5. verify_ball.py glide.npz generates foot loads and clearances. fall.py reproduces a perturbed run beyond the termination threshold.

## Credits and license

Independent experiment inspired by AGIBOT X2. The A3 Ultra T3.0 model and meshes come from [AgibotTech](https://github.com/AgibotTech/A3-A3U-robot-model/tree/4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77). Changes include locked upper joints, position servos, a flat floor, the sphere and visualization settings. Code and bundled model are distributed under [MulanPSL-2.0](../../LICENSE). The videos show original simulation renders.
