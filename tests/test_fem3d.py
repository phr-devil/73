"""Tests of the independent 3D solid hyperelastic bilayer FEM benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.fem3d import problem as P
from benchmarks.fem3d import ablation as AB
from benchmarks.fem3d.solid_fem_q2 import SolidFEMQ2, SolidSpecQ2, _GP1, _lag, _shape_27


def _tiny_fem(nx: int = 3) -> SolidFEMQ2:
    return SolidFEMQ2(SolidSpecQ2(nx=nx, ny=nx, t_back=0.04, nz_back=1, t_skin=0.10,
                                  nz_skin=1, load_basis_sigma=0.14, n_load_steps=1))


def test_q2_shape_functions_partition_unity():
    for px, py, pz in ((0.0, 0.0, 0.0), (_GP1[0], _GP1[2], 0.3), (0.7, -0.2, 0.9)):
        vals, dN = _shape_27(px, py, pz)
        assert abs(vals.sum() - 1.0) < 1e-13
        assert np.all(np.abs(dN.sum(axis=0)) < 1e-12)


def test_q2_observation_of_quadratic_displacement_is_exact():
    """The Gauss-point -> node -> sensor projection reproduces a quadratic field."""
    fem = _tiny_fem(3)
    X = fem.X
    a, b, c = 0.03, -0.02, 0.015
    u = np.zeros_like(X)
    u[:, 0] = a * X[:, 0] ** 2 + b * X[:, 1] * X[:, 2]
    u[:, 1] = c * X[:, 0] * X[:, 1] + 0.5 * a * X[:, 2] ** 2
    u[:, 2] = 0.01 * X[:, 0] + b * X[:, 1] ** 2
    E_num = fem.observe(u, None, xy=P.SENSOR_XY, plane="top").reshape(-1, 3)
    xs, ys = P.SENSOR_XY
    z = fem.zs[-1]
    n = xs.size
    F = np.zeros((n, 3, 3))
    F[:, 0, 0] = 2 * a * xs + 1.0
    F[:, 0, 1] = b * z
    F[:, 0, 2] = b * ys
    F[:, 1, 0] = c * ys
    F[:, 1, 1] = c * xs + 1.0
    F[:, 1, 2] = a * z
    F[:, 2, 0] = 0.01
    F[:, 2, 1] = 2 * b * ys
    F[:, 2, 2] = 1.0
    E11 = 0.5 * (F[:, 0, 0] ** 2 + F[:, 1, 0] ** 2 + F[:, 2, 0] ** 2 - 1.0)
    E12 = 0.5 * (F[:, 0, 0] * F[:, 0, 1] + F[:, 1, 0] * F[:, 1, 1]
                 + F[:, 2, 0] * F[:, 2, 1])
    E22 = 0.5 * (F[:, 0, 1] ** 2 + F[:, 1, 1] ** 2 + F[:, 2, 1] ** 2 - 1.0)
    ref = np.stack([E11, E12, E22], axis=-1)
    assert np.max(np.abs(E_num - ref)) < 1e-12


def test_q2_newton_equilibrium_and_reaction_balance():
    """A small 3D frame solves, keeps det F > 0 and balances bottom vs top load."""
    fem = _tiny_fem(3)
    b = P.nominal_bending("A")
    b = dict(b, A=float(b["A"]) * 0.1)
    ub = P.bottom_bc(fem, "bend", b)
    cx, cy = fem.contact_xy
    p = 1e-3 * np.exp(-((cx - 0.5) ** 2 + (cy - 0.5) ** 2) / (2 * 0.13 ** 2))
    pre = fem.solve(ub, np.zeros((fem.n_nodes, 3)), n_steps=1)
    assert pre.converged
    sol = fem.solve(ub, fem.contact_force(p), u0=pre.u, n_steps=1)
    assert sol.converged
    assert sol.min_detF > 0.5
    bal = abs(sol.bottom_reaction.sum() + sol.top_applied.sum()) / abs(sol.top_applied.sum())
    assert bal < 1e-8
    E = fem.observe(sol.u, pre.u, xy=P.SENSOR_XY, plane="top")
    assert E.shape == (P.M_SENSOR, P.M_SENSOR, 3)
    assert np.all(np.isfinite(E))
    q = P.peak_amplitude(E)
    assert q.shape == (P.M_SENSOR, P.M_SENSOR)
    assert q.min() >= 0.0


def test_bending_shapes_are_boundary_compatible():
    """w, w_x, w_y and the second derivatives vanish at the boundary (no edge singularity)."""
    for key in ("A", "B", "C"):
        b = P.nominal_bending(key)
        kind = P.REGIMES[key]["kind"]
        for t in (0.0, 1.0):
            w, wx, wy, ux, uy = P.bending_field(kind, np.array([t]), np.array([0.4]), b)
            assert abs(float(w[0])) < 1e-14
            assert abs(float(wx[0])) < 1e-13
            assert abs(float(wy[0])) < 1e-13
        # bubble derivatives vanish at the edge as well
        phi, dphi = P._phi(np.array([0.0, 1.0])), P._dphi(np.array([0.0, 1.0]))
        assert np.all(np.abs(phi) < 1e-15)
        assert np.all(np.abs(dphi) < 1e-14)


def test_press_field_and_normalisation():
    poses = [(0.5, 0.5, 1.0, 0.13)]
    p = P.press_field(poses, P.SENSOR_XY)
    assert p.shape == (P.M_SENSOR ** 2,)
    assert p.max() <= 1.0 + 1e-12 and p.min() > 0.0
    G0 = np.eye(P.M_SENSOR ** 2)
    pn = P._normalise(p, G0, P.Q_TARGET)
    assert abs(float(np.max(G0 @ pn)) - P.Q_TARGET) < 1e-12


def test_wilson_interval_and_helpers():
    lo, hi = AB._wilson(30, 30)
    assert 0.8 < lo <= hi <= 1.0
    lo, hi = AB._wilson(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.5
    assert AB._safe_decision(None, None, 1.0) == "NO_INTERVAL"
    assert AB._safe_decision(0.5, 0.8, 1.0) == "CERTIFIED_SAFE"
    assert AB._safe_decision(1.2, 2.0, 1.0) == "CERTIFIED_UNSAFE"
    assert AB._safe_decision(0.8, 1.2, 1.0) == "ABSTAIN"


def test_fit_kernel_is_nonnegative_and_additive():
    """The calibrated operator is G0 >= 0 and reproduces an additive reading exactly."""
    rng = np.random.default_rng(3)
    K, N = 8, 5
    G_true = rng.uniform(0.0, 1.0, size=(N, K))
    R = np.zeros((K, N, 3))                             # equibiaxial: lam_max = E11
    for k in range(K):
        R[k, :, 0] = G_true[:, k]
        R[k, :, 2] = G_true[:, k]
    loads = P.design_loads(n_random=32)[:, :K]
    G, diag = P.fit_kernel(R, loads)
    assert np.all(G >= 0.0)
    assert diag["fit_rel_sup"] < 1e-10
    p = rng.uniform(0.0, 1.0, size=K)
    assert abs(float(np.max(np.abs(G @ p - G_true @ p)))) < 1e-8

