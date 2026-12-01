"""Differential IK with proportional feedback, joint-velocity saturation and a watchdog.

Control law:  qdot = J^+(q) (pdot* + kp (p* - p(q))),  then  q <- q + dt * qdot.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from classical.kinematics import JOINT_LIMITS, Array, fk, jacobian

TargetFn = Callable[[float], tuple[Array, Array]]


def pseudo_inverse(jac: Array) -> Array:
    return np.linalg.pinv(jac)


def damped_pseudo_inverse(jac: Array, damping: float) -> Array:
    """Damped least squares: J^T (J J^T + lambda^2 I)^-1."""
    rows = jac.shape[0]
    return jac.T @ np.linalg.inv(jac @ jac.T + damping**2 * np.eye(rows))


@dataclass(frozen=True)
class ControllerConfig:
    kp: float = 5.0
    dt: float = 0.01
    qdot_max: float = 10.0
    damping: float = 0.0
    feedforward: bool = True
    max_saturated_steps: int = 100
    divergence_factor: float = 3.0


@dataclass(frozen=True)
class Episode:
    t: Array
    q: Array
    p: Array
    p_ref: Array
    qdot: Array
    saturated: NDArray[np.bool_]
    stop_reason: str | None

    @property
    def error(self) -> Array:
        return np.linalg.norm(self.p_ref - self.p, axis=1)

    @property
    def final_error(self) -> float:
        return float(self.error[-1])

    def settle_time(self, threshold: float = 1e-3) -> float | None:
        """First time after which the error stays below the threshold."""
        above = np.nonzero(self.error >= threshold)[0]
        if len(above) == 0:
            return 0.0
        last = above[-1]
        if last == len(self.error) - 1:
            return None
        return float(self.t[last + 1])


def static_target(p_target: Array) -> TargetFn:
    p_target = np.asarray(p_target, dtype=float)
    velocity = np.zeros(2)
    return lambda _t: (p_target, velocity)


def circle_target(center: Array, radius: float, omega: float) -> TargetFn:
    center = np.asarray(center, dtype=float)

    def target(t: float) -> tuple[Array, Array]:
        angle = omega * t
        position = center + radius * np.array([np.cos(angle), np.sin(angle)])
        velocity = radius * omega * np.array([-np.sin(angle), np.cos(angle)])
        return position, velocity

    return target


def control_step(
    q: Array, p_ref: Array, pdot_ref: Array, config: ControllerConfig
) -> tuple[Array, bool]:
    """Return the saturated joint velocity and whether saturation was hit."""
    jac = jacobian(q)
    if config.damping > 0.0:
        jac_inv = damped_pseudo_inverse(jac, config.damping)
    else:
        jac_inv = pseudo_inverse(jac)

    task_velocity = config.kp * (p_ref - fk(q))
    if config.feedforward:
        task_velocity = task_velocity + pdot_ref

    qdot = jac_inv @ task_velocity
    saturated = bool(np.any(np.abs(qdot) > config.qdot_max))
    return np.clip(qdot, -config.qdot_max, config.qdot_max), saturated


def run_episode(
    q0: Array,
    target: TargetFn,
    config: ControllerConfig,
    duration: float,
) -> Episode:
    steps = int(round(duration / config.dt))
    q = np.asarray(q0, dtype=float).copy()

    ts, qs, ps, refs, qdots, sats = [], [], [], [], [], []
    stop_reason: str | None = None
    saturated_streak = 0
    p_ref0, _ = target(0.0)
    error_budget = config.divergence_factor * max(float(np.linalg.norm(p_ref0 - fk(q))), 0.1)

    for k in range(steps + 1):
        t = k * config.dt
        p_ref, pdot_ref = target(t)
        qdot, saturated = control_step(q, p_ref, pdot_ref, config)

        ts.append(t)
        qs.append(q.copy())
        ps.append(fk(q))
        refs.append(p_ref)
        qdots.append(qdot)
        sats.append(saturated)

        saturated_streak = saturated_streak + 1 if saturated else 0
        if saturated_streak >= config.max_saturated_steps:
            stop_reason = "watchdog: joint velocity saturated"
            break
        if np.linalg.norm(p_ref - fk(q)) > error_budget:
            stop_reason = "watchdog: error diverged"
            break

        q = np.clip(q + config.dt * qdot, *JOINT_LIMITS)

    return Episode(
        t=np.array(ts),
        q=np.array(qs),
        p=np.array(ps),
        p_ref=np.array(refs),
        qdot=np.array(qdots),
        saturated=np.array(sats),
        stop_reason=stop_reason,
    )
