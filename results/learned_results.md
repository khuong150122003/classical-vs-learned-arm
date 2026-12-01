| model | shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | gripper | overall MSE | overall RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline: action = current state | 46.06 | 52.68 | 34.75 | 17.52 | 7.45 | 17.41 | 29.31 | 5.41 |
| baseline: mean training action | 1590.09 | 1398.09 | 900.36 | 172.83 | 262.52 | 74.75 | 733.11 | 27.08 |
| MLP a) current state -> 1 action | 8.71 | 12.65 | 8.03 | 5.03 | 1.32 | 6.64 | 7.06 | 2.66 |
| MLP b) 3-step state history -> 1 action | 4.88 | 6.27 | 4.31 | 2.57 | 0.82 | 3.07 | 3.65 | 1.91 |
| MLP c) current state -> 4-action chunk | 8.94 | 14.18 | 8.58 | 5.20 | 1.39 | 6.67 | 7.50 | 2.74 |
