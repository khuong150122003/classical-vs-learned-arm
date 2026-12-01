"""Kinematics of a planar 2-link arm with joint angles q = [theta1, theta2]."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

LINK_LENGTH = 1.0
JOINT_LIMITS = (-np.pi, np.pi)


def wrap_angle(angle: Array | float) -> Array:
    return np.arctan2(np.sin(angle), np.cos(angle))


def elbow_position(q: Array, l1: float = LINK_LENGTH) -> Array:
    return np.array([l1 * np.cos(q[0]), l1 * np.sin(q[0])])


def fk(q: Array, l1: float = LINK_LENGTH, l2: float = LINK_LENGTH) -> Array:
    """End-effector position p(q)."""
    t1, t12 = q[0], q[0] + q[1]
    return np.array(
        [
            l1 * np.cos(t1) + l2 * np.cos(t12),
            l1 * np.sin(t1) + l2 * np.sin(t12),
        ]
    )


def jacobian(q: Array, l1: float = LINK_LENGTH, l2: float = LINK_LENGTH) -> Array:
    """Analytic Jacobian dp/dq."""
    t1, t12 = q[0], q[0] + q[1]
    return np.array(
        [
            [-l1 * np.sin(t1) - l2 * np.sin(t12), -l2 * np.sin(t12)],
            [l1 * np.cos(t1) + l2 * np.cos(t12), l2 * np.cos(t12)],
        ]
    )


def is_singular(
    q: Array, tol: float = 1e-3, l1: float = LINK_LENGTH, l2: float = LINK_LENGTH
) -> bool:
    """True when det J = l1 * l2 * sin(theta2) is close to zero (theta2 = 0 or +-pi)."""
    return bool(abs(np.linalg.det(jacobian(q, l1, l2))) < tol)


def ik_analytic(p: Array, l1: float = LINK_LENGTH, l2: float = LINK_LENGTH) -> list[Array]:
    """Closed-form IK. Returns [elbow_up, elbow_down], or [] if p is out of reach."""
    x, y = float(p[0]), float(p[1])
    cos_t2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if abs(cos_t2) > 1.0 + 1e-9:
        return []
    cos_t2 = float(np.clip(cos_t2, -1.0, 1.0))
    sin_t2 = np.sqrt(1.0 - cos_t2 * cos_t2)

    solutions = []
    for sign in (-1.0, 1.0):
        t2 = np.arctan2(sign * sin_t2, cos_t2)
        t1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(t2), l1 + l2 * np.cos(t2))
        solutions.append(wrap_angle(np.array([t1, t2])))
    return solutions


@dataclass(frozen=True)
class IKResult:
    q: Array
    converged: bool
    iterations: int
    error: float


def ik_iterative(
    p_target: Array,
    q0: Array,
    max_iters: int = 200,
    tol: float = 1e-8,
    damping: float = 1e-2,
    max_step: float = 0.3,
    l1: float = LINK_LENGTH,
    l2: float = LINK_LENGTH,
) -> IKResult:
    """Solve min_q ||p(q) - p*||^2 with damped Gauss-Newton steps of bounded size."""
    q = np.asarray(q0, dtype=float).copy()
    error = p_target - fk(q, l1, l2)
    for i in range(1, max_iters + 1):
        jac = jacobian(q, l1, l2)
        step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(2), error)
        step_norm = np.linalg.norm(step)
        if step_norm > max_step:
            step *= max_step / step_norm
        q = wrap_angle(q + step)
        error = p_target - fk(q, l1, l2)
        if np.linalg.norm(error) < tol:
            return IKResult(q, True, i, float(np.linalg.norm(error)))
    return IKResult(q, False, max_iters, float(np.linalg.norm(error)))
