# classical-vs-learned-arm

Two ways to control a robot arm: classical kinematics with Jacobian feedback control on a simulated
2-link arm, and a behavioral-cloning policy trained with LeRobot on a real SO-101 dataset.

Work in progress.

## Setup

Requires Python 3.12+ (LeRobot 0.7 needs it).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[learned,dev]"
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Classical control (2-link planar arm)

```bash
pip install -e ".[dev]"
python -m classical.simulate
pytest
```

The simulation takes about 30 seconds on a laptop CPU and writes plots, GIFs and CSV summaries to
`results/`. Add `--no-gifs` for a run of a few seconds.

| Gain sweep | Target outside the workspace | Circle tracking |
| --- | --- | --- |
| ![gain sweep](results/gain_sweep.png) | ![singularity](results/singularity.png) | ![tracking](results/tracking.png) |

![reach with kp = 5](results/gain_sweep_kp5.gif)

## Dataset: `lerobot/svla_so101_pickplace`

```bash
pip install -e ".[learned,dev]"
python -m data.explore_dataset --episodes 10
```

A real SO-101 arm, teleoperated with a leader arm, picking a pink Lego brick and placing it in a
transparent box. 50 episodes, 11,939 frames at 30 fps (6 to 10 s per episode), two 640x480 cameras
(`up` and `side`). `observation.state` and `action` are both 6-dim: five arm joints plus the gripper,
in LeRobot's normalized position range (about -100 to 100, gripper 0 to 100).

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
URLs with Windows path separators and fails with a 404 on Windows. The script tries streaming first
and falls back to `LeRobotDataset` with a subset of episodes.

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

![camera frames](results/dataset_camera_frames.png)

## Learned policy (behavioral cloning)

```bash
python -m learned.train --window all --epochs 20
python -m learned.evaluate
```

Training all three windows on the 50 episodes takes about 40 seconds on a laptop CPU. The spec smoke
run `python -m learned.train --window chunk --epochs 20 --max-episodes 10 --device auto` takes
about 7 seconds.

Setup:

- Input `observation.state` (6 joints), target `action` (6 joints), both normalized with the mean
  and std from `meta/stats.json`. No camera input.
- Train/validation split by episode (40/10), so no validation frame has a neighbouring frame in
  the training set.
- MLP with 3 hidden layers of 256 units, AdamW, cosine learning rate, batch 64, 20 epochs.
- Three temporal windows defined with LeRobot `delta_timestamps` and snapped to the 30 fps frame
  grid (0.1 s = 3 frames). Frames outside an episode are padded and masked out of the loss.

| Window | `observation.state` offsets | `action` offsets |
| --- | --- | --- |
| a) single | 0.0 | 0.0 |
| b) history | -0.2, -0.1, 0.0 | 0.0 |
| c) chunk | 0.0 | 0.0, 0.1, 0.2, 0.3 |

`LeRobotDataset.__getitem__` decodes both camera videos for every sample even when only low-dim
features are needed. `learned/dataset.py` resolves the windows with LeRobot's own
`get_delta_indices` and `delta_window` on the in-memory state and action columns instead, and a
test checks that the windows match `LeRobotDataset(delta_timestamps=...)` exactly.

### Results

MSE of the action at time t on the 10 validation episodes, in dataset units (seed 0):

| model | shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | gripper | overall MSE | overall RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline: action = current state | 46.06 | 52.68 | 34.75 | 17.52 | 7.45 | 17.41 | 29.31 | 5.41 |
| baseline: mean training action | 1590.09 | 1398.09 | 900.36 | 172.83 | 262.52 | 74.75 | 733.11 | 27.08 |
| MLP a) current state -> 1 action | 8.71 | 12.65 | 8.03 | 5.03 | 1.32 | 6.64 | 7.06 | 2.66 |
| MLP b) 3-step state history -> 1 action | 4.88 | 6.27 | 4.31 | 2.57 | 0.82 | 3.07 | 3.65 | 1.91 |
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
