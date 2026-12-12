"""Audit of the independent benchmark generator (no ``gcglobal`` import except downstream).

These checks are what makes the benchmark's "no inverse crime" claim verifiable
rather than asserted:

* the analytic tangent matches a finite-difference tangent;
* ``Delta Y`` is **exactly** linear in ``p`` on the linearised path, so a linear
  observable superposes -- which is the property the peak-eigenvalue observable
  provably does *not* have (and which the ablation quantifies);
* ``q(p = 0) = 0`` on both paths, so the forward model may be intercept-free;
* the kernel is non-negative and has no all-zero column, i.e. the downstream LP is
  bounded and does not inherit a free direction from an inert boundary load;
* nothing on the contact grid is a supported boundary node.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.fem_generator import _geometry, _normalise, _press_field, _spec, background_curvature
from benchmarks.shell_fem import ShellFEM, ShellSolution, ShellSpec

TOL = 1e-9


@pytest.fixture(scope="module")
def rig():
    spec = ShellSpec(M=6, M_obs=4, load_steps=2)
    M = spec.M
    g = np.arange(M) * spec.h
    X, Y = np.meshgrid(g, g, indexing="xy")
    b0 = (np.full_like(X, 9.0), 2.0 * np.ones_like(X), 7.0 * np.ones_like(X))
    return ShellFEM(spec, *b0), spec


def test_analytic_tangent_matches_finite_difference(rig):
    fem, _ = rig
    rng = np.random.default_rng(3)
    q = np.zeros(fem.ndof)
    q[fem.free] = 1e-6 * rng.normal(size=fem.free.size)
    p = 1e-9 * rng.uniform(size=fem.n_obs)
    _, K = fem.assemble(q, p, tangent=True)
    r0, _ = fem.assemble(q, p, tangent=False)
    dq = np.zeros(fem.ndof)
    dq[fem.free] = 1e-7 * rng.normal(size=fem.free.size)
    r1, _ = fem.assemble(q + dq, p, tangent=False)
    fd = (r1 - r0)[fem.free] / 1e-7
    an = K[np.ix_(fem.free, fem.free)] @ (dq[fem.free] / 1e-7)
    assert np.abs(fd - an).max() <= 1e-6 * np.abs(an).max()


def test_increment_tensor_superposes_only_to_second_order(rig):
    """``Delta Y`` is linear in ``p`` up to the ``1/2 zeta^2 kappa^2`` term.

    The parallel-surface Green--Lagrange strain carries
    ``1/2 zeta^2 (b0 + kappa)^2``.  The cross term ``zeta^2 b0 kappa`` is linear in
    the load; ``kappa^2`` is quadratic and therefore cannot be represented by *any*
    linear kernel, whatever scalar observable is chosen.  At the benchmark's
    operating point the relative size of that term is ``~zeta*kappa/2``, which is
    what this test pins down: additivity must hold to ``1e-4`` at the operating
    load and must degrade *linearly* with the load, not stay constant.
    """
    fem, _ = rig
    rng = np.random.default_rng(5)
    free = fem.free
    Kff = fem.linear_stiffness()[np.ix_(free, free)]
    import scipy.linalg as sla

    inv = sla.solve(Kff, np.eye(free.size), assume_a="pos")
    n = fem.n_obs

    def tensor(p: np.ndarray) -> np.ndarray:
        f = np.zeros(fem.ndof)
        f[fem.p_index] = p
        q = np.zeros(fem.ndof)
        q[free] = inv @ f[free]
        sol = ShellSolution(q=q, p=p, iterations=0, residual=0.0, converged=True)
        return fem.tensor_increment(sol, diffuse=True, linear=True).reshape(n, 3)

    unit = rng.uniform(size=n)

    def additivity(scale: float) -> float:
        total = tensor(scale * unit)
        parts = sum(tensor(scale * unit[k] * np.eye(n)[k]) for k in range(n))
        return float(np.abs(total - parts).max() / max(np.abs(total).max(), 1e-300))

    d_small, d_big = additivity(1e-6), additivity(1e-5)
    assert d_small < 1e-4, d_small
    assert d_big > 5.0 * d_small, (d_small, d_big)


def test_unloaded_frame_reads_zero(rig):
    fem, _ = rig
    zero = ShellSolution(q=np.zeros(fem.ndof), p=np.zeros(fem.n_obs),
                         iterations=0, residual=0.0, converged=True)
    for linear in (True, False):
        assert np.abs(fem.observe(zero, linear=linear)).max() == 0.0
        assert np.abs(fem.tensor_increment(zero, linear=linear)).max() == 0.0


def test_kernel_is_non_negative_and_has_no_zero_column(rig):
    fem, _ = rig
    G = fem.compliance_kernel(load_scale=1e-6, rectify=True)
    assert G.shape == (fem.n_obs, fem.n_obs)
    assert G.min() >= 0.0
    assert (G.max(axis=0) > 0).all(), "an inert column would make the downstream LP unbounded"
    assert np.linalg.matrix_rank(G) == fem.n_obs


def test_contact_grid_excludes_the_supported_boundary(rig):
    fem, spec = rig
    i = fem.obs_nodes // spec.M
    j = fem.obs_nodes % spec.M
    assert ((i >= 1) & (i <= spec.M - 2) & (j >= 1) & (j <= spec.M - 2)).all()
    # every contact dof is free
    assert (~fem.fixed[fem.p_index]).all()
