"""Tests for irb4600_kinematics.py.  Run from the code/ directory:  pytest"""
import numpy as np
import pytest

from irb4600_kinematics import fk, fk_closed, ik, pose_error, wrap, Q0, R0, d

RNG = np.random.default_rng(0)
RANDOM_Q = RNG.uniform(-np.pi, np.pi, (500, 6))


# --- forward kinematics ----------------------------------------------------
def test_home_pose():
    T = fk(np.zeros(6))
    np.testing.assert_allclose(T[:3, :3], R0, atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], Q0, atol=1e-12)


@pytest.mark.parametrize("q_deg, q_expected", [
    ([0, 0, 0, 0, 0, 0], [1.5799, 0.0, 1.6055]),
    ([0, -45, 0, 0, 0, 0], [0.2704, 0.0, 2.2270]),
    ([30, -20, 40, 10, -30, 60], [1.0332, 0.5830, 1.1170]),
])
def test_report_table2_positions(q_deg, q_expected):
    """Positions from Table 2 of the report (CoppeliaSim values, 4 decimals)."""
    T = fk_closed(np.radians(q_deg))
    np.testing.assert_allclose(T[:3, 3], q_expected, atol=5e-5)


def test_report_table2_orientation():
    T = fk_closed(np.radians([30, -20, 40, 10, -30, 60]))
    expected = [[-0.3423, -0.2890, 0.8940],
                [0.8740, 0.2514, 0.4159],
                [-0.3449, 0.9237, 0.1665]]
    np.testing.assert_allclose(T[:3, :3], expected, atol=5e-5)


def test_closed_form_matches_product():
    for q in RANDOM_Q:
        np.testing.assert_allclose(fk_closed(q), fk(q), atol=1e-12)


def test_rotation_is_orthonormal():
    for q in RANDOM_Q[:50]:
        R = fk(q)[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)


# --- inverse kinematics ----------------------------------------------------
def test_ik_round_trip_recovers_original():
    for q in RANDOM_Q:
        T = fk(q)
        sols = ik(T, q_ref=q)
        assert sols.shape[1] == 6 and len(sols) in (4, 8)
        assert np.linalg.norm(wrap(sols[0] - q)) < 1e-6
        for s in sols:
            ep, eo = pose_error(fk(s), T)
            assert ep < 1e-9 and eo < 1e-9


def test_ik_unreachable_returns_empty():
    T = np.eye(4)
    T[:3, 3] = [10.0, 0.0, 0.0]
    sols = ik(T)
    assert sols.shape == (0, 6)


def test_ik_wrist_singularity():
    """theta5 = 0: only theta4 + theta6 is defined, but the pose must still match."""
    q = np.radians([20, -10, 30, 25, 0, 40])
    T = fk(q)
    sols = ik(T, q_ref=q)
    assert len(sols) > 0
    for s in sols:
        ep, eo = pose_error(fk(s), T)
        assert ep < 1e-9 and eo < 1e-9


def test_ik_wrist_centre_on_base_axis():
    """Wrist centre on the z0 axis: theta1 is free and taken from q_ref."""
    # Tool pointing up with the wrist centre at (0, 0, 2) m, directly above the base.
    Rd = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)
    T = np.eye(4)
    T[:3, :3] = Rd
    T[:3, 3] = np.array([0.0, 0.0, 2.0]) + d * Rd[:, 2]
    sols = ik(T, q_ref=np.zeros(6))
    for s in sols:
        ep, eo = pose_error(fk(s), T)
        assert ep < 1e-9 and eo < 1e-9


# --- helpers ---------------------------------------------------------------
def test_wrap_range():
    a = np.linspace(-10, 10, 1001)
    w = wrap(a)
    assert np.all(w >= -np.pi) and np.all(w < np.pi)
    np.testing.assert_allclose(np.cos(w), np.cos(a), atol=1e-12)


def test_pose_error_identity_and_known_rotation():
    T = fk(np.radians([10, 20, 30, 40, 50, 60]))
    assert pose_error(T, T) == pytest.approx((0.0, 0.0), abs=1e-12)
    T2 = T.copy()
    c, s = np.cos(0.3), np.sin(0.3)
    T2[:3, :3] = T[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    T2[:3, 3] += [0.0, 0.0, 0.01]
    ep, eo = pose_error(T, T2)
    assert ep == pytest.approx(0.01)
    assert eo == pytest.approx(0.3)
