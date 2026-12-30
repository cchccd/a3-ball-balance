# Training and evaluation

Use a separate Python 3.12 environment with NVIDIA GPU support. Local runs used Windows, RTX 4070 SUPER, PyTorch 2.14.1+cu130, mjlab 1.6.2 and MuJoCo Warp 3.11. Install a CUDA-enabled torch build compatible with your driver first. Check that torch.cuda.is_available() is true.

~~~sh
python -m pip install -r training/requirements.txt
python -m training.ppo lift --resume weights/ppo_0500.pt --until 850
python -m training.export runs/lift_0650.pt my_lift --strong
python -m ball_lab.score my_lift
python -m ball_lab.film --out comparison.mp4
~~~

The supplied iteration 500 checkpoint includes actor, critic and optimizer. The two video policies use an equal 150 additional updates. The lift run continued to 850. For the gentle branch use track and export with --track. The film command renders the two bundled 650 actors. Set BALL_FONT to a TrueType font path if needed. See the [track](../results/track.log.txt) and [lift](../results/lift.log.txt) logs. Throughput counts transitions across worlds, excludes initialization and varies with hardware.

To rebuild the base and the independent contact-reward branch from scratch, run the following. Substitute runs/ppo_0500.pt in the lift command to use your own base.

~~~sh
python -m training.ppo ppo --until 1200
python -m training.ppo step --resume runs/ppo_0500.pt --until 1100
python -m training.export runs/step_0650.pt my_step
~~~

The original balance, step and fast actors correspond to ppo_0500, step_0650 and step_0950. The trainer uses seed 417, 1024 worlds, 32 transitions per update, four epochs of four minibatches, GAE 0.95, discount 0.99 and PPO clipping 0.2. Each restart resets worlds and RNG. GPU retraining can diverge from the saved runs.

The 54 inputs include relative XY, height, orientation, joint angles, base and joint velocities, ball velocities and previous action. Separate actor and critic MLPs use ELU layers of width 192 and 128. Each actor produces 12 offsets clipped to ±0.32 rad. The reference branches add phase-dependent hip, knee and ankle offsets outside the network. The lift bonus uses a geometric support proxy, without checking actual load. RMSE compares physical clearance with the same nominal 31 mm peak curve in every row.

Training uses a reduced collision model at 250 Hz. CPU evaluation uses the full scene at 500 Hz. Both update actions at 50 Hz. The archived hybrid controller has its own height cutoff and initialization. A local version check on that controller reached 30 s on 4.2 and about 19 s on 3.11. Keep the two environments separate.
