# classical-vs-learned-arm

[![CI](https://github.com/khuong150122003/classical-vs-learned-arm/actions/workflows/ci.yml/badge.svg)](https://github.com/khuong150122003/classical-vs-learned-arm/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khuong150122003/classical-vs-learned-arm/blob/main/notebooks/colab_quickstart.ipynb)

Two ways to make a robot arm move where it should: Jacobian-based feedback control derived from a
kinematic model, and a behavioral-cloning policy learned from real SO-101 demonstrations with
LeRobot.

![2-link arm reaching a target with P feedback control](results/gain_sweep_kp5.gif)

## Why this project

Classical robotics builds the controller from a model: geometry gives forward kinematics, the
Jacobian gives the local map from joint to Cartesian velocities, and a feedback law closes the
loop. For a 2-link arm this is exact, cheap and fully explainable.

Unit 2 of the Hugging Face Robotics Course lists where that approach struggles:

- **Integration.** Perception, state estimation, planning and control are separate modules, and
  errors pile up at every interface.
- **Scalability.** Every new task or robot means new models, new tuning and new engineering.
- **Modeling.** Real contact, friction, backlash and deformable objects are hard to model well.
- **Ignoring data.** A hand-built controller does not improve from the growing amount of recorded
  robot data.

Learning-based robotics attacks those points by fitting a policy directly to demonstrations. This
repo does both on problems I could run on a laptop: the classical pipeline on a simulated 2-link
arm, and imitation learning on a real 6-DOF dataset. They are two approaches to the same problem
family, **not** a head-to-head benchmark: the robots, tasks and metrics differ.

## 1. Classical control on a 2-link planar arm

Both links have length $l = 1$, joints $q = [\theta_1, \theta_2]$ are limited to $[-\pi, \pi]$.

Forward kinematics and Jacobian:

```math
p(q) = \begin{bmatrix} l\cos\theta_1 + l\cos(\theta_1+\theta_2) \\ l\sin\theta_1 + l\sin(\theta_1+\theta_2) \end{bmatrix},
\qquad
J(q) = \begin{bmatrix} -l\sin\theta_1 - l\sin(\theta_1+\theta_2) & -l\sin(\theta_1+\theta_2) \\ l\cos\theta_1 + l\cos(\theta_1+\theta_2) & l\cos(\theta_1+\theta_2) \end{bmatrix}
```

$\det J = l^2 \sin\theta_2$, so the arm is singular when it is fully stretched or folded
($\theta_2 = 0$ or $\pm\pi$). The Jacobian is checked against finite differences in the tests.

Inverse kinematics is solved two ways and compared in
[`results/ik_comparison.csv`](results/ik_comparison.csv): the closed-form solution returns both
elbow-up and elbow-down configurations, while the iterative solver of
$\min_q \lVert p(q) - p^* \rVert^2$ (damped Gauss-Newton with a step limit) converges to whichever
one is closer to its initial guess.

Differential IK with proportional feedback, integrated with $dt = 0.01$ s:

```math
\dot q = J^+(q)\left(\dot p^* + k_p\,(p^* - p(q))\right), \qquad q \leftarrow q + dt\,\dot q
```

Safety layer: $|\dot q|$ is saturated at 10 rad/s, joints are clipped to their limits, and a
watchdog stops the episode if the error grows past 3x its initial value or the joint velocity
stays saturated for 100 consecutive steps (1 s).

### Gain sweep

![gain sweep](results/gain_sweep.png)

| $k_p$ | final error [m] | settle time (< 1 mm) | outcome |
| ---: | ---: | ---: | --- |
| 0.5 | 0.29 | not within 3 s | too slow |
| 5 | < 1e-6 | 1.40 s | smooth, no saturation |
| 50 | < 1e-6 | 0.15 s | fast, saturates briefly at the start |
| 150 | < 1e-6 | 0.11 s | oscillates: the error flips sign every step |
| 250 | 0.057 | never | unstable, stopped by the watchdog after 0.99 s |

Near the target the closed loop behaves like $e_{k+1} = (1 - k_p\,dt)\,e_k$. A scan over $k_p$
finds oscillation from $k_p = 110$ ($k_p\,dt > 1$) and divergence from $k_p = 210$
($k_p\,dt > 2$), exactly what the discrete-time analysis predicts. The useful range depends on
$dt$, not only on the gain.

### Target outside the workspace

The target $(2.5, 1.0)$ is $2.69$ m away, beyond the $2l = 2$ m reach. The arm stretches toward it,
$\theta_2 \to 0$, and the Jacobian becomes singular.

![singularity](results/singularity.png)

| Pseudo-inverse $J^+$ | Damped least squares $J^\top (JJ^\top + \lambda^2 I)^{-1}$, $\lambda = 0.2$ |
| --- | --- |
| ![pseudo-inverse](results/singularity_pinv.gif) | ![damped least squares](results/singularity_dls.gif) |

With the plain pseudo-inverse the tiny singular value is inverted, $\dot q$ hits the saturation,
$\theta_2$ chatters around zero and the watchdog stops the run after about 1 s. Damped least
squares trades a little accuracy for bounded joint velocities: the arm settles pointing at the
target with an error of 0.693 m, which is the best possible ($|p^*| - 2l$).

### Tracking a moving target

A circle of radius 0.4 m at 2 rad/s, with $k_p = 5$:

![tracking](results/tracking.png)

| Feedback only | Feedback + feedforward $\dot p^*$ |
| --- | --- |
| ![feedback only](results/tracking_feedback_only.gif) | ![feedforward](results/tracking_feedforward.gif) |

Feedback alone only reacts to an error that already exists, so it lags by a constant
$r\omega/\sqrt{k_p^2 + \omega^2} = 0.149$ m, matching the measurement. Adding the target velocity
as feedforward cuts the error to about 1 mm.

**Takeaways:** the gain must respect the time step, singularities need damping or a watchdog, and
a known reference velocity should be fed forward instead of left to feedback.

## 2. Data: `lerobot/svla_so101_pickplace`

A real SO-101 arm, teleoperated with a leader arm, picks a pink Lego brick and places it in a
transparent box. 50 episodes, 11,939 frames at 30 fps (6 to 10 s per episode), two 640x480
cameras (`up` and `side`). `observation.state` and `action` are both 6-dim: five arm joints plus
the gripper, in LeRobot's normalized position range (about -100 to 100, gripper 0 to 100).

How a `LeRobotDataset` (format v3.0) is stored on the Hub:

| Path | Content |
| --- | --- |
| `data/chunk-000/file-000.parquet` | tabular data, one row per frame: state, action, timestamp, indices |
| `videos/<camera>/chunk-000/file-000.mp4` | one MP4 per camera, episodes concatenated |
| `meta/info.json` | fps, features with dtypes and shapes, path templates |
| `meta/stats.json` | min, max, mean and std per feature, used for normalization |
| `meta/tasks.parquet` | task strings (`tasks.jsonl` in format v2.1) |
| `meta/episodes/` | per-episode length, row range in the parquet file, time range in each video |

Format v3 packs many episodes into each file, so loading 3 episodes with `LeRobotDataset` still
downloads the full 86 MB. `StreamingLeRobotDataset` avoids that, but in LeRobot 0.7.0 it builds Hub
URLs with Windows path separators and fails with a 404 on Windows. The exploration script tries
streaming first and falls back to `LeRobotDataset` with a subset of episodes.

![camera frames](results/dataset_camera_frames.png)

![trajectories](results/dataset_trajectories.png)

What the data shows before training anything:

- The dashed action leads the solid state by a few frames. The action is the leader arm position
  and the follower lags behind it, so predicting `action[t]` from `state[t]` is mostly predicting
  where the arm goes next.
- The gripper action drops to 0 when grasping while the measured state stays around 7: the brick
  blocks the fingers. The action is a command, not a reachable position.
- Many frames sit at rest poses (shoulder_lift at -100, elbow_flex at 100), and the distributions
  are multimodal. A regression policy trained with MSE averages between modes.

![action distribution](results/dataset_action_distribution.png)

## 3. Learned policy: behavioral cloning

- Input `observation.state` (6 joints), target `action` (6 joints), both normalized with the mean
  and std from `meta/stats.json`. No camera input.
- Train/validation split by episode (40/10), so no validation frame has a neighbouring frame in
  the training set.
- MLP with 3 hidden layers of 256 units, AdamW, cosine learning rate, batch 64, 20 epochs.
- Three temporal windows defined with LeRobot `delta_timestamps` and snapped to the 30 fps frame
  grid (0.1 s = 3 frames). Frames outside an episode are padded and masked out of the loss.

| Window | `observation.state` offsets [s] | `action` offsets [s] |
| --- | --- | --- |
| a) single | 0.0 | 0.0 |
| b) history | -0.2, -0.1, 0.0 | 0.0 |
| c) chunk | 0.0 | 0.0, 0.1, 0.2, 0.3 |

`LeRobotDataset.__getitem__` decodes both camera videos for every sample even when only low-dim
features are needed. [`learned/dataset.py`](learned/dataset.py) resolves the windows with
LeRobot's own `get_delta_indices` and `delta_window` on the in-memory state and action columns
instead, and a test checks that the windows match `LeRobotDataset(delta_timestamps=...)` exactly.
Training all three windows on all 50 episodes takes about 40 seconds on a laptop CPU.

### Results

MSE of the action at time t on the 10 validation episodes, in dataset units (seed 0):

| model | shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | gripper | overall MSE | overall RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline: action = current state | 46.06 | 52.68 | 34.75 | 17.52 | 7.45 | 17.41 | 29.31 | 5.41 |
| baseline: mean training action | 1590.09 | 1398.09 | 900.36 | 172.83 | 262.52 | 74.75 | 733.11 | 27.08 |
| MLP a) current state -> 1 action | 8.71 | 12.65 | 8.03 | 5.03 | 1.32 | 6.64 | 7.06 | 2.66 |
| MLP b) 3-step state history -> 1 action | 4.88 | 6.27 | 4.31 | 2.57 | 0.82 | 3.07 | **3.65** | **1.91** |
| MLP c) current state -> 4-action chunk | 8.94 | 14.18 | 8.58 | 5.20 | 1.39 | 6.67 | 7.50 | 2.74 |

Over three seeds (three different validation splits), overall MSE is 29.3 for the copy-state
baseline, 6.8 for a), 3.4 for b) and 7.2 for c). The ranking b < a <= c holds for every seed.

Error of each step of the chunk predicted by c), compared with holding the current state:

| offset | MLP chunk MSE | hold current state MSE |
| --- | ---: | ---: |
| 0.0 s | 7.50 | 29.31 |
| 0.1 s | 17.43 | 78.92 |
| 0.2 s | 29.43 | 146.35 |
| 0.3 s | 42.34 | 227.11 |

![validation episode](results/learned_val_episode.png)

![training curves](results/learned_training_curves.png)

The chunk curve is averaged over 4 future steps, so its loss is not comparable with a) and b).

### What this does and does not show

- Every MLP beats copying the current state by about 4x. The leader arm is a few frames ahead of the
  follower, and the gripper is commanded to 0 while the brick keeps it at about 7. The MLP learns
  both from the pose alone.
- History halves the error. Three states 0.1 s apart give the velocity, and the velocity tells
  the policy where the leader arm already is.
- Chunking does not improve the first action, and the error grows with the offset. Its benefits in
  the literature (smoother execution, fewer policy calls, less compounding error) only show up in
  closed loop, which an offline single-step MSE cannot measure.
- This is offline evaluation only. Nothing was run on a robot or in a simulator, so there is no
  task success rate. A low MSE does not guarantee the brick ends up in the box: small errors
  compound once the policy's own actions move the arm into states it never saw.
- The policy is blind. It has no camera input, so it cannot know where the brick is. It works here
  because the brick and box are in nearly the same place in every episode. Move the brick and this
  policy will reach for the old position.
- MSE regression averages between modes. When demonstrations disagree (pause or move, open or
  close), the prediction lands in between, which can be an action no demonstrator took.
- Normalization uses `meta/stats.json`, computed over all 50 episodes including the validation
  ones. Only the per-joint mean and std leak, but it is not a perfectly clean split.
- Not done: the optional image input and the LeRobot ACT baseline.

## Comparison

Two approaches to the same problem family, on different robots and tasks. The last column is not
comparable across rows.

| Approach | Needs a model? | Handles camera input? | Generalizes to a new robot? | Result here |
| --- | --- | --- | --- | --- |
| Classical: differential IK + P feedback | Yes: link lengths and the Jacobian, derived by hand | No: the target must arrive as coordinates from a separate perception module | Only by re-deriving its kinematics, but needs no data | Converges to < 1e-6 m in 1.4 s ($k_p = 5$), stability limits predicted analytically, singularity handled with DLS |
| Learned: behavioral cloning MLP | No kinematic model, but needs 50 demonstrations | Not in this MLP; image-conditioned policies (ACT, diffusion, VLAs) do | Only with new demonstrations from that robot | Offline action MSE 3.4 (RMSE about 1.9 units) with state history, 8x better than copying the state; no closed-loop success rate |

## How to run

Requires Python 3.12+ (LeRobot 0.7 needs it).

```bash
git clone https://github.com/khuong150122003/classical-vs-learned-arm.git
cd classical-vs-learned-arm
python -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` instead.

Classical part only (numpy, matplotlib, pillow; under 2 minutes from a fresh clone):

```bash
pip install -e ".[dev]"
python -m classical.simulate
pytest -m "not dataset"
```

Dataset and learned policy (adds torch and LeRobot, downloads about 86 MB from the Hub):

```bash
pip install -e ".[learned,dev]"
python -m data.explore_dataset --episodes 10
python -m learned.train --window all --epochs 20
python -m learned.evaluate
pytest
```

Quick smoke run of a single window: `python -m learned.train --window chunk --epochs 20 --max-episodes 10 --device auto`.
Or open the [Colab notebook](notebooks/colab_quickstart.ipynb) and run everything in the browser.

## Project structure

```text
classical-vs-learned-arm/
├── classical/
│   ├── kinematics.py        fk, jacobian, is_singular, analytic and iterative IK
│   ├── controller.py        differential IK + P feedback, saturation, joint limits, watchdog, DLS
│   └── simulate.py          gain sweep, singularity, tracking, IK comparison -> results/
├── data/
│   └── explore_dataset.py   metadata, trajectories, action distribution, camera frames
├── learned/
│   ├── dataset.py           delta_timestamps windows, episode split, normalization
│   ├── model.py             MLP policy (single action or chunk), masked MSE
│   ├── train.py             CLI training script
│   └── evaluate.py          per-joint MSE, baselines, chunk horizon, plots
├── notebooks/
│   └── colab_quickstart.ipynb
├── tests/                   pytest, network tests marked "dataset"
├── results/                 plots, GIFs and CSV tables referenced in this README
└── .github/workflows/ci.yml ruff + pytest on every push
```

CI installs only the core dependencies, runs `ruff check`, `ruff format --check`,
`pytest -m "not dataset"` and a classical simulation smoke run. Tests that need LeRobot or the
Hub are skipped there and run locally with `pytest`.

## What I learned

- A controller that is stable in continuous time can oscillate or diverge once discretized.
  $k_p\,dt$ is the number to watch, and the simulation confirmed the analytic thresholds.
- Singularities are not an edge case: any target out of reach drives the arm into one. Damped
  least squares and a watchdog are cheap insurance.
- Reading the data before training paid off. The action-leads-state lag and the gripper offset
  explained most of what the MLP learned and why history helps.
- Library APIs move fast. LeRobot 0.7 changed the dataset format (v3), split dependencies into
  extras, and has a Windows bug in streaming. Printing `meta.features` and checking my windows
  against the library's own output in a test was more reliable than following older tutorials.
- An honest baseline matters. "The loss went down" means little until it is compared with
  copying the current state.

## Next steps

- Closed-loop evaluation in simulation (for example a MuJoCo SO-101 model) to measure task
  success instead of offline MSE.
- Add camera input and train LeRobot's ACT or diffusion policy on the same data.
- Reinforcement learning and the other imitation learning units of the course, as they come out.

## Credits

- [Hugging Face Robotics Course](https://huggingface.co/learn/robotics-course), units 0 to 2.
- [LeRobot](https://github.com/huggingface/lerobot) and the
  [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace)
  dataset.

MIT License.
