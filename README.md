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
