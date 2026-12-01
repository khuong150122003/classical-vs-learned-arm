import numpy as np
import pytest

from classical.controller import (
    ControllerConfig,
    circle_target,
    control_step,
    damped_pseudo_inverse,
    run_episode,
    static_target,
)
from classical.kinematics import fk, ik_analytic, jacobian

Q0 = np.array([-0.5, 1.5])
REACHABLE = np.array([0.5, 1.3])
OUTSIDE = np.array([2.5, 1.0])


@pytest.mark.parametrize("kp", [5.0, 50.0])
def test_converges_to_reachable_target(kp: float) -> None:
    episode = run_episode(Q0, static_target(REACHABLE), ControllerConfig(kp=kp), duration=3.0)
    assert episode.stop_reason is None
    assert episode.final_error < 1e-6
    np.testing.assert_allclose(fk(episode.q[-1]), REACHABLE, atol=1e-6)


def test_joint_velocity_is_saturated() -> None:
    config = ControllerConfig(kp=500.0, qdot_max=2.0)
    qdot, saturated = control_step(Q0, REACHABLE, np.zeros(2), config)
    assert saturated
    assert np.all(np.abs(qdot) <= config.qdot_max)


def test_watchdog_stops_unstable_gain() -> None:
    config = ControllerConfig(kp=250.0)
    episode = run_episode(Q0, static_target(REACHABLE), config, duration=3.0)
    assert episode.stop_reason is not None
    assert episode.t[-1] < 3.0


def test_joints_stay_within_limits() -> None:
    episode = run_episode(Q0, static_target(OUTSIDE), ControllerConfig(kp=5.0), duration=2.0)
    assert np.all(np.abs(episode.q) <= np.pi)


def test_damped_least_squares_handles_outside_target() -> None:
    config = ControllerConfig(kp=5.0, damping=0.2)
    episode = run_episode(np.array([0.2, 1.0]), static_target(OUTSIDE), config, duration=4.0)
    assert episode.stop_reason is None
    assert np.abs(episode.qdot).max() < config.qdot_max
    assert episode.final_error == pytest.approx(np.linalg.norm(OUTSIDE) - 2.0, abs=1e-3)


def test_damped_pseudo_inverse_matches_inverse_when_damping_is_zero() -> None:
    jac = jacobian(np.array([0.4, 1.1]))
    np.testing.assert_allclose(damped_pseudo_inverse(jac, 0.0), np.linalg.inv(jac), atol=1e-10)


def test_feedforward_removes_tracking_lag() -> None:
    radius, omega, kp = 0.4, 2.0, 5.0
    target = circle_target(np.array([1.0, 0.6]), radius, omega)
    q0 = ik_analytic(target(0.0)[0])[1]
    lag = {}
    for feedforward in (False, True):
        config = ControllerConfig(kp=kp, feedforward=feedforward)
        episode = run_episode(q0, target, config, duration=4.0)
        lag[feedforward] = episode.error[200:].mean()
    assert lag[False] == pytest.approx(radius * omega / np.hypot(kp, omega), rel=0.02)
    assert lag[True] < 0.01
