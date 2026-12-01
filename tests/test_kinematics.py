import numpy as np
import pytest

from classical.kinematics import fk, ik_analytic, ik_iterative, is_singular, jacobian

RNG = np.random.default_rng(0)
RANDOM_Q = RNG.uniform(-np.pi, np.pi, size=(20, 2))


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ([0.0, 0.0], [2.0, 0.0]),
        ([np.pi / 2, 0.0], [0.0, 2.0]),
        ([0.0, np.pi / 2], [1.0, 1.0]),
        ([np.pi / 2, -np.pi / 2], [1.0, 1.0]),
        ([0.0, np.pi], [0.0, 0.0]),
    ],
)
def test_fk_known_values(q: list[float], expected: list[float]) -> None:
    np.testing.assert_allclose(fk(np.array(q)), expected, atol=1e-12)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_jacobian_matches_finite_differences(q: np.ndarray) -> None:
    eps = 1e-6
    numeric = np.zeros((2, 2))
    for j in range(2):
        dq = np.zeros(2)
        dq[j] = eps
        numeric[:, j] = (fk(q + dq) - fk(q - dq)) / (2 * eps)
    np.testing.assert_allclose(jacobian(q), numeric, atol=1e-8)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_jacobian_determinant_is_sin_theta2(q: np.ndarray) -> None:
    assert np.linalg.det(jacobian(q)) == pytest.approx(np.sin(q[1]), abs=1e-12)


@pytest.mark.parametrize("theta2", [0.0, np.pi, -np.pi])
def test_singular_configurations(theta2: float) -> None:
    assert is_singular(np.array([0.7, theta2]))


def test_regular_configuration_is_not_singular() -> None:
    assert not is_singular(np.array([0.7, 1.0]))


@pytest.mark.parametrize("q", RANDOM_Q)
def test_analytic_ik_round_trip(q: np.ndarray) -> None:
    p = fk(q)
    solutions = ik_analytic(p)
    assert len(solutions) == 2
    for solution in solutions:
        np.testing.assert_allclose(fk(solution), p, atol=1e-9)
    assert solutions[0][1] <= 0.0 <= solutions[1][1]


def test_analytic_ik_returns_empty_when_unreachable() -> None:
    assert ik_analytic(np.array([2.5, 0.0])) == []


@pytest.mark.parametrize("q", RANDOM_Q[:10])
def test_iterative_ik_round_trip(q: np.ndarray) -> None:
    p = fk(q)
    if np.linalg.norm(p) < 0.05:
        pytest.skip("target too close to the base")
    result = ik_iterative(p, np.array([0.3, 0.3]))
    assert result.converged
    np.testing.assert_allclose(fk(result.q), p, atol=1e-7)


def test_iterative_ik_follows_initial_guess() -> None:
    p = np.array([1.2, 0.8])
    up, down = ik_analytic(p)
    np.testing.assert_allclose(ik_iterative(p, np.array([0.3, -0.3])).q, up, atol=1e-6)
    np.testing.assert_allclose(ik_iterative(p, np.array([0.3, 0.3])).q, down, atol=1e-6)
