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
