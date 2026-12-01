# classical-vs-learned-arm

[![CI](https://github.com/khuong150122003/classical-vs-learned-arm/actions/workflows/ci.yml/badge.svg)](https://github.com/khuong150122003/classical-vs-learned-arm/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khuong150122003/classical-vs-learned-arm/blob/main/notebooks/colab_quickstart.ipynb)

Robot arm control done two ways: Jacobian feedback control on a simulated 2-link arm, and a
behavioral cloning policy trained on real SO-101 data with LeRobot.

![2-link arm reaching a target](results/gain_sweep_kp5.gif)

## Why

I built this after Units 0-2 of the Hugging Face Robotics Course. I come from web development and
wanted to actually implement both sides instead of just reading about them.

The classical way: write down the kinematics, take the Jacobian, close the loop with a feedback
law. For a 2-link arm that works perfectly and every number can be explained. The course lists
where it breaks down on real robots:

- integration: perception, planning and control are separate modules and errors add up between them
- scalability: a new task or a new robot means modeling and tuning again
- modeling: contact, friction and deformable objects are hard to model
- ignoring data: the controller doesn't get better from recorded robot data

Learning from demonstrations is the answer the course moves to. Note that the two halves of this
repo use different robots and different tasks (2-link sim vs real 6-DOF arm), so this is not a
benchmark of one against the other.

## Part 1: classical control

2-link planar arm, both links $l = 1$, $q = [\theta_1, \theta_2]$, joint limits $[-\pi, \pi]$.

```math
p(q) = \begin{bmatrix} l\cos\theta_1 + l\cos(\theta_1+\theta_2) \\ l\sin\theta_1 + l\sin(\theta_1+\theta_2) \end{bmatrix},
\qquad
J(q) = \begin{bmatrix} -l\sin\theta_1 - l\sin(\theta_1+\theta_2) & -l\sin(\theta_1+\theta_2) \\ l\cos\theta_1 + l\cos(\theta_1+\theta_2) & l\cos(\theta_1+\theta_2) \end{bmatrix}
```

$\det J = l^2 \sin\theta_2$, so the arm is singular at $\theta_2 = 0$ (stretched) and
$\theta_2 = \pm\pi$ (folded). The tests check $J$ against finite differences.

IK is done twice: the closed-form solution (returns elbow-up and elbow-down), and an iterative
solver for $\min_q \lVert p(q) - p^* \rVert^2$ (damped Gauss-Newton with a step limit). The
iterative one only finds the solution closest to where it starts, see
[ik_comparison.csv](results/ik_comparison.csv).

Controller, with $dt = 0.01$ s:

```math
\dot q = J^+(q)\left(\dot p^* + k_p\,(p^* - p(q))\right), \qquad q \leftarrow q + dt\,\dot q
```

$|\dot q|$ is clipped to 10 rad/s, joints are clipped to their limits, and a watchdog stops the run
if the error grows to 3x the initial error or $\dot q$ stays saturated for 100 steps in a row.

### Gain sweep

![gain sweep](results/gain_sweep.png)

| $k_p$ | final error [m] | settle time (< 1 mm) | |
| ---: | ---: | ---: | --- |
| 0.5 | 0.29 | - | too slow |
| 5 | < 1e-6 | 1.40 s | smooth |
| 50 | < 1e-6 | 0.15 s | fast, saturates for a few steps at the start |
| 150 | < 1e-6 | 0.11 s | error flips sign every step |
| 250 | 0.057 | - | unstable, watchdog stops it at 0.99 s |

Close to the target the error update is roughly $e_{k+1} = (1 - k_p\,dt)\,e_k$, so it should
oscillate once $k_p\,dt > 1$ and blow up once $k_p\,dt > 2$. Scanning $k_p$ in steps of 10 gives
oscillation from 110 and divergence from 210, which matches. So the max usable gain depends on
$dt$.

### Target out of reach

Target $(2.5, 1.0)$ is 2.69 m away but the arm only reaches 2 m. It stretches out, $\theta_2$ goes
to 0 and $J$ becomes singular.

![singularity](results/singularity.png)

| pseudo-inverse $J^+$ | damped least squares $J^\top (JJ^\top + \lambda^2 I)^{-1}$, $\lambda = 0.2$ |
| --- | --- |
| ![pinv](results/singularity_pinv.gif) | ![dls](results/singularity_dls.gif) |

With $J^+$ the small singular value gets inverted, $\dot q$ saturates, $\theta_2$ jitters around 0
and the watchdog kills the run after about 1 s. DLS keeps $\dot q$ bounded and the arm just points
at the target and stays there, error 0.693 m, which is the closest it can get ($|p^*| - 2$).

### Moving target

Circle with radius 0.4 m at 2 rad/s, $k_p = 5$:

![tracking](results/tracking.png)

| feedback only | feedback + feedforward $\dot p^*$ |
| --- | --- |
| ![feedback](results/tracking_feedback_only.gif) | ![feedforward](results/tracking_feedforward.gif) |

Feedback only lags behind by a constant 0.149 m ($r\omega/\sqrt{k_p^2 + \omega^2}$). With the
target velocity added as feedforward the error drops to about 1 mm.

## Part 2: the dataset

[`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace):
a real SO-101 arm, teleoperated with a leader arm, putting a pink Lego brick into a box.
50 episodes, 11,939 frames, 30 fps, 6-10 s per episode, two cameras (`up`, `side`, 640x480).
`observation.state` and `action` are both 6 values (5 joints + gripper), roughly -100 to 100.

How the files look on the Hub (LeRobotDataset format v3.0):

| path | what's in it |
| --- | --- |
| `data/chunk-000/file-000.parquet` | one row per frame: state, action, timestamp, indices |
| `videos/<camera>/chunk-000/file-000.mp4` | one MP4 per camera, all episodes back to back |
| `meta/info.json` | fps, features, dtypes, shapes |
| `meta/stats.json` | min/max/mean/std per feature |
| `meta/tasks.parquet` | task strings (was `tasks.jsonl` in v2.1) |
| `meta/episodes/` | length of each episode and where it sits in the parquet and video files |

Since v3 puts all episodes in the same files, loading 3 episodes with `LeRobotDataset` still
downloads the whole 86 MB. `StreamingLeRobotDataset` would avoid that, but in LeRobot 0.7.0 it
builds the Hub URL with `\` on Windows and gets a 404. The script tries streaming and falls back
to `LeRobotDataset`.

![camera frames](results/dataset_camera_frames.png)

![trajectories](results/dataset_trajectories.png)

A few things I noticed before training:

- action (dashed) is a few frames ahead of state (solid). The action is the leader arm and the
  follower lags behind, so predicting `action[t]` from `state[t]` means guessing where the arm is
  going.
- when grasping, the gripper action goes to 0 but the state stays around 7 because the brick is
  in the way.
- a lot of frames are at the rest pose and the distributions have several peaks, which is bad
  news for a model trained with MSE.

![action distribution](results/dataset_action_distribution.png)

## Part 3: behavioral cloning

Setup:

- input `observation.state`, target `action`, normalized with mean/std from `meta/stats.json`
- no images
- split by episode, 40 train / 10 val, so val frames never have neighbors in the train set
- MLP 3x256, AdamW, cosine LR, batch 64, 20 epochs

Three windows, set with `delta_timestamps` and rounded to whole frames (0.1 s = 3 frames at 30 fps):

| window | state offsets [s] | action offsets [s] |
| --- | --- | --- |
| a) single | 0.0 | 0.0 |
| b) history | -0.2, -0.1, 0.0 | 0.0 |
| c) chunk | 0.0 | 0.0, 0.1, 0.2, 0.3 |

`LeRobotDataset.__getitem__` decodes both videos for every sample, even if you only need the state.
That made training slow for no reason, so [learned/dataset.py](learned/dataset.py) uses LeRobot's
`get_delta_indices` and `delta_window` directly on the state/action columns. There's a test that
compares the result with `LeRobotDataset(delta_timestamps=...)` and they match. Training all three
windows takes about 40 s on my laptop CPU.

### Results

MSE of the action at time t on the 10 val episodes, in dataset units (seed 0):

| model | shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | gripper | MSE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline: action = current state | 46.06 | 52.68 | 34.75 | 17.52 | 7.45 | 17.41 | 29.31 | 5.41 |
| baseline: mean train action | 1590.09 | 1398.09 | 900.36 | 172.83 | 262.52 | 74.75 | 733.11 | 27.08 |
| a) state -> 1 action | 8.71 | 12.65 | 8.03 | 5.03 | 1.32 | 6.64 | 7.06 | 2.66 |
| b) 3 states -> 1 action | 4.88 | 6.27 | 4.31 | 2.57 | 0.82 | 3.07 | 3.65 | 1.91 |
| c) state -> 4 actions | 8.94 | 14.18 | 8.58 | 5.20 | 1.39 | 6.67 | 7.50 | 2.74 |

I also ran seeds 1 and 2 (different val episodes each time). Averages: baseline 29.3, a) 6.8,
b) 3.4, c) 7.2. Same order every time.

Chunk error per step, vs just holding the current state:

| offset | chunk MLP | hold state |
| --- | ---: | ---: |
| 0.0 s | 7.50 | 29.31 |
| 0.1 s | 17.43 | 78.92 |
| 0.2 s | 29.43 | 146.35 |
| 0.3 s | 42.34 | 227.11 |

![validation episode](results/learned_val_episode.png)

![training curves](results/learned_training_curves.png)

(The chunk loss is averaged over 4 steps, so don't compare its curve with a and b directly.)

### How to read this

The MLPs beat copying the state by about 4x, mostly by learning the leader-follower lag and the
gripper offset. Giving it 3 past states halves the error again, since that gives it the velocity.
Chunking doesn't help the first action and gets worse further out. Where chunking is supposed to
help (smoother motion, less drift) only shows up when you run the policy on the robot, which I
didn't do.

Limitations:

- offline only. No robot, no sim, so no success rate. Low MSE doesn't mean the brick goes in the
  box, errors pile up once the arm drifts into states it never saw.
- no camera, so the policy has no idea where the brick is. It only works because the brick is in
  roughly the same spot every episode.
- MSE averages between different ways people did the task, which can give an action nobody took.
- `meta/stats.json` is computed over all 50 episodes, so the normalization has seen the val
  episodes (only mean/std, but still).
- didn't get to the image input or the ACT baseline.

## Comparison

Different robots and tasks, so the last column isn't apples to apples.

| | needs a model? | camera input? | new robot? | result here |
| --- | --- | --- | --- | --- |
| classical (diff IK + P control) | yes, link lengths + Jacobian | no, needs the target as coordinates | re-derive the kinematics, no data needed | < 1e-6 m error in 1.4 s at $k_p = 5$ |
| learned (BC MLP) | no, but needs 50 demos | not this MLP (ACT / diffusion / VLAs do) | needs new demos | val MSE 3.4 with history, about 8x better than copying state, no success rate |

## Running it

Python 3.12+ (LeRobot 0.7 requires it).

```bash
git clone https://github.com/khuong150122003/classical-vs-learned-arm.git
cd classical-vs-learned-arm
python -m venv .venv
source .venv/bin/activate
```

(`.venv\Scripts\activate` on Windows.)

Classical part only, takes about a minute from a fresh clone:

```bash
pip install -e ".[dev]"
python -m classical.simulate
pytest -m "not dataset"
```

Dataset + learned part (installs torch and LeRobot, downloads ~86 MB):

```bash
pip install -e ".[learned,dev]"
python -m data.explore_dataset --episodes 10
python -m learned.train --window all --epochs 20
python -m learned.evaluate
pytest
```

Quick run with one window: `python -m learned.train --window chunk --epochs 20 --max-episodes 10 --device auto`

Or just use the [Colab notebook](notebooks/colab_quickstart.ipynb).

CI runs ruff, the tests without the `dataset` marker, and the simulation. The tests that need
LeRobot or download data only run locally.

## Layout

```text
classical/
  kinematics.py       fk, jacobian, is_singular, IK (analytic + iterative)
  controller.py       diff IK + P control, saturation, joint limits, watchdog, DLS
  simulate.py         all the experiments -> results/
data/
  explore_dataset.py  metadata, plots
learned/
  dataset.py          delta_timestamps windows, episode split, normalization
  model.py            MLP (one action or a chunk)
  train.py            training CLI
  evaluate.py         per-joint MSE, baselines, plots
notebooks/            Colab quickstart
tests/
results/              plots, GIFs, CSVs used in this README
```

## Notes to self

- a controller that's fine in continuous time can still oscillate after discretization, $k_p\,dt$
  is what matters
- any unreachable target puts the arm in a singularity, so DLS + a watchdog are worth having
- looking at the data first explained most of what the model ended up learning
- LeRobot changes fast (v3 format, extras, the Windows streaming bug). Printing `meta.features` and
  testing against the library's own output was more useful than old tutorials
- always compare against a dumb baseline. The loss going down means nothing on its own

## Next

- run the policy in closed loop in a sim (MuJoCo SO-101) to get a real success rate
- add images and try ACT or a diffusion policy
- the RL and imitation learning units when they come out

## Credits

[Hugging Face Robotics Course](https://huggingface.co/learn/robotics-course) and
[LeRobot](https://github.com/huggingface/lerobot). MIT license.
