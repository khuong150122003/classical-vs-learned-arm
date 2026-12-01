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
