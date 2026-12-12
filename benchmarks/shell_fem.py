"""Independent nonlinear Kirchhoff shell FEM -- benchmark data generator.

This module shares **nothing** with ``gcglobal``: no linear superposition, no
finite-difference stencils, no kernel, no Codazzi machinery.  It is a
from-scratch total-Lagrangian Newton--Raphson solver on a structured grid:

* **in-plane**: bilinear Q1 ``(u, v)`` with the shallow-shell / von Karman
  strain  ``E = sym(grad u) + 1/2 grad(w) (x) grad(w) - b0 * w``.  The
  ``-b0 w`` term is the membrane-bending coupling of a curved reference
  configuration: under background curvature an out-of-plane deflection is
  resisted by membrane action, i.e. the local contact stiffness rises with
  ``b0`` -- the *stress-stiffening* effect the benchmark must contain;
* **bending**: Bogner--Fox--Schmit C1 bicubic Hermite (``w, w_x, w_y, w_xy``),
  so the curvature is a genuine second derivative of the field rather than a
  difference stencil;
* **material**: St Venant--Kirchhoff plane stress with bending stiffness
  ``t^3/12``;
* **load**: nodal normal forces, optionally passed through a nonlocal
  anisotropic Poisson smoother with Neumann (no-flux) boundaries, which is how
  the finite size of the specimen leaks into the measured field;
* **observation**: the *exact* parallel-surface Green--Lagrange strain at
  normal offset ``zeta``,

      E^(zeta) = E - zeta * b + 1/2 * zeta^2 * b @ b ,      b = b0 + kappa ,

  with ``kappa = -(w_,xx, w_,yy, w_,xy)`` the curvature change.  The
  ``1/2 zeta^2 b^2`` term is the second-order geometric correction of the
  offset surface and is kept explicitly (it is a few per cent of the leading
  ``-zeta b`` term, so it is numerically visible, not decorative).  The offset
  is taken **negative** (``zeta = -t/2``): that is the face on the far side of
  the indenter, the one in *tension* under a press.  Observing the face *under*
  the indenter instead would make the amplitude vanish -- or go negative --
  exactly where the contact is, and the recovered load field would be carried
  entirely by the surrounding ring.

* **domain**: the FE grid carries one element of boundary layer all round; the
  contact *and* the sensor array live on the interior nodes only
  (``M_obs = M - 2``).  A load applied on the supported edge is inert (its
  ``w`` dof is constrained), so a kernel over the whole grid would have
  all-zero columns there -- a free direction of the downstream LP and hence an
  unbounded ``max sum p``.  Physically there is no contact on the support
  either.

The reported scalar amplitude is the *incremental* peak parallel-surface strain

      q_u = max(0, lam_max(Y_u)) ,   Y_u = E^(zeta)_u - E^(zeta)_u |_(p=0)

i.e. the change caused by the load, rectified at zero because the read-out
chain (a contact-compliance transducer) cannot report negative compliance.
``q(0) = 0`` by construction, which is what lets the *linear* forward model
``q ~ G0 p`` have no intercept -- gcglobal's downstream LP admits only
``p >= 0``.

Everything is deterministic given ``(M, b0, eps_stretch, p)``; the only random
draw lives in the sampler of :mod:`benchmarks.fem_generator`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.linalg as sla

__all__ = ["ShellSpec", "ShellSolution", "ShellFEM"]

_SQ3 = 1.0 / np.sqrt(3.0)
_GP = np.array([0.5 - 0.5 * _SQ3, 0.5 + 0.5 * _SQ3])
_GW = np.array([0.5, 0.5])

# local element corners, counter-clockwise in the reference rectangle
_CORNER_A = (0, 1, 1, 0)  # xi side  (0 = left, 1 = right)
_CORNER_B = (0, 0, 1, 1)  # eta side (0 = bottom, 1 = top)


def _hermite(s: float, h: float):
    """Value and physical derivatives of the four cubic Hermite functions.

    ``[H0, H1, H2, H3]`` interpolate ``[w_left, h*w_x_left, w_right,
    h*w_x_right]`` on ``[0, 1]``; the returned derivatives are with respect to
    the *physical* coordinate (already divided by ``h``).
    """
    s2, s3 = s * s, s * s * s
    v = np.array([1.0 - 3.0 * s2 + 2.0 * s3, h * (s - 2.0 * s2 + s3),
                  3.0 * s2 - 2.0 * s3, h * (-s2 + s3)])
    d1 = np.array([(-6.0 * s + 6.0 * s2) / h, 1.0 - 4.0 * s + 3.0 * s2,
                   (6.0 * s - 6.0 * s2) / h, -2.0 * s + 3.0 * s2])
    d2 = np.array([(-6.0 + 12.0 * s) / h**2, (-4.0 + 6.0 * s) / h,
                   (6.0 - 12.0 * s) / h**2, (-2.0 + 6.0 * s) / h])
    return v, d1, d2


@dataclass
class ShellSpec:
    """Physical and numerical parameters of the specimen."""

    #: finite-element grid (``M_obs + 2``: one element boundary layer all round)
    M: int = 10
    #: observation / contact grid -- the *interior* nodes of the FE grid
    M_obs: int = 8
    thickness: float = 4.0e-3
    modulus: float = 1.0
    poisson: float = 0.30
    #: normal offset of the observed parallel surface; negative = the surface on
    #: the far side of the indenter (the one in *tension* under a downward press)
    zeta: float = -2.0e-3
    #: nonlocal anisotropic Poisson smoothing of the measured field
    ell: float = 0.12
    theta_deg: float = 25.0
    aniso: float = 0.15
    #: prescribed in-plane prestrain on the boundary (non-isometric regime)
    eps_stretch: float = 0.0
    load_steps: int = 4
    newton_tol: float = 1e-11
    newton_max: int = 30

    @property
    def h(self) -> float:
        return 1.0 / (self.M - 1)

    def plane_stress_C(self) -> np.ndarray:
        E, nu = self.modulus, self.poisson
        f = E / (1.0 - nu * nu)
        return f * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])


@dataclass
class ShellSolution:
    q: np.ndarray  # (6*M*M,) full dof vector
    p: np.ndarray  # (M*M,) applied nodal normal forces
    iterations: int
    residual: float
    converged: bool
    load_scale: float = 1.0

    # ------------------------------------------------------------------ fields
    def dof(self, k: int) -> np.ndarray:
        return self.q[k::6]


class ShellFEM:
    """Structured-grid Q1/BFS shell with Newton--Raphson equilibrium."""

    # dof layout per node: 0 u, 1 v, 2 w, 3 w_x, 4 w_y, 5 w_xy
    NDOF = 6

    def __init__(self, spec: ShellSpec, b0_11: np.ndarray, b0_12: np.ndarray,
                 b0_22: np.ndarray):
        self.spec = spec
        self.M = int(spec.M)
        self.M_obs = int(spec.M_obs)
        if self.M_obs < 3 or self.M_obs > self.M - 2 + 2:
            raise ValueError("M_obs must lie in [3, M]")
        self.obs_off = (self.M - self.M_obs) // 2
        if self.obs_off < 1:
            raise ValueError("the observation grid must exclude the supported boundary")
        b0 = np.asarray(b0_11, dtype=float), np.asarray(b0_12, dtype=float), np.asarray(b0_22, dtype=float)
        for a in b0:
            if a.shape != (self.M, self.M):
                raise ValueError("background curvature must be (M, M)")
        self.b0 = b0
        self.h = spec.h
        self.C = spec.plane_stress_C()
        self.D = (spec.thickness**3 / 12.0) * self.C
        self.n_nodes = self.M * self.M
        self.ndof = self.NDOF * self.n_nodes

        self._build_topology()
        self._build_tables()
        self._build_lumping()
        self._build_diffusion()
        self._build_bcs()

    # ------------------------------------------------------------------ setup
    def _build_topology(self) -> None:
        M = self.M
        eid, conn = [], []
        for i in range(M - 1):
            for j in range(M - 1):
                eid.append((i, j))
                conn.append([
                    i * M + j,
                    i * M + (j + 1),
                    (i + 1) * M + (j + 1),
                    (i + 1) * M + j,
                ])
        self.elem_ij = eid
        self.conn = np.asarray(conn, dtype=np.int64)  # (ne, 4)
        self.n_elem = len(eid)
        # local dof indices (ne, 24)
        loc = []
        for c in range(4):
            for k in range(self.NDOF):
                loc.append(self.NDOF * self.conn[:, c] + k)
        self.elem_dofs = np.stack(loc, axis=1)  # (ne, 24) column order 6*c+k

    def _build_tables(self) -> None:
        """Precompute shape data at every Gauss point of every element."""
        ne, ngp = self.n_elem, 4
        h = self.h
        self.B_lin = np.zeros((ne, ngp, 3, 24))
        self.B_b0 = np.zeros((ne, ngp, 3, 24))
        self.B_k = np.zeros((ne, ngp, 3, 24))
        self.Wv = np.zeros((ne, ngp, 24))
        self.Wx = np.zeros((ne, ngp, 24))
        self.Wy = np.zeros((ne, ngp, 24))

        for e, (i, j) in enumerate(self.elem_ij):
            bb = (self.b0[0][i, j] + self.b0[0][i, j + 1]
                  + self.b0[0][i + 1, j + 1] + self.b0[0][i + 1, j]) / 4.0
            b12 = (self.b0[1][i, j] + self.b0[1][i, j + 1]
                   + self.b0[1][i + 1, j + 1] + self.b0[1][i + 1, j]) / 4.0
            b22 = (self.b0[2][i, j] + self.b0[2][i, j + 1]
                   + self.b0[2][i + 1, j + 1] + self.b0[2][i + 1, j]) / 4.0
            for g in range(ngp):
                xi = _GP[g % 2]
                eta = _GP[g // 2]
                # ---- bilinear Q1 for (u, v)
                N = np.array([(1 - xi) * (1 - eta), xi * (1 - eta), xi * eta, (1 - xi) * eta])
                dNx = np.array([-(1 - eta), (1 - eta), eta, -eta]) / h
                dNy = np.array([-(1 - xi), -xi, xi, (1 - xi)]) / h

                # ---- BFS bicubic Hermite for the w family
                Vx, D1x, D2x = _hermite(xi, h)
                Vy, D1y, D2y = _hermite(eta, h)

                w_v = np.zeros(24)
                w_x = np.zeros(24)
                w_y = np.zeros(24)
                w_xx = np.zeros(24)
                w_yy = np.zeros(24)
                w_xy = np.zeros(24)
                for c in range(4):
                    ax, by = _CORNER_A[c], _CORNER_B[c]
                    for t in range(4):
                        px = 2 * ax + (t & 1)
                        py = 2 * by + ((t >> 1) & 1)
                        col = 6 * c + 2 + t
                        w_v[col] = Vx[px] * Vy[py]
                        w_x[col] = D1x[px] * Vy[py]
                        w_y[col] = Vx[px] * D1y[py]
                        w_xx[col] = D2x[px] * Vy[py]
                        w_yy[col] = Vx[px] * D2y[py]
                        w_xy[col] = D1x[px] * D1y[py]

                row0 = np.zeros(24)
                row1 = np.zeros(24)
                row2 = np.zeros(24)
                for c in range(4):
                    row0[6 * c + 0] = dNx[c]
                    row1[6 * c + 1] = dNy[c]
                    row2[6 * c + 0] = dNy[c]
                    row2[6 * c + 1] = dNx[c]

                self.B_lin[e, g] = np.stack([row0, row1, row2])
                self.B_b0[e, g] = np.stack([-bb * w_v, -b22 * w_v, -2.0 * b12 * w_v])
                self.B_k[e, g] = np.stack([-w_xx, -w_yy, -w_xy])
                self.Wv[e, g] = w_v
                self.Wx[e, g] = w_x
                self.Wy[e, g] = w_y

    def _build_diffusion(self) -> None:
        """``S = (I + ell^2 L)^-1`` with an anisotropic Neumann Laplacian."""
        M, h = self.M, self.h
        th = np.deg2rad(self.spec.theta_deg)
        c2, s2 = np.cos(th) ** 2, np.sin(th) ** 2
        a_par, a_perp = 1.0, self.spec.aniso
        A_xx = a_par * c2 + a_perp * s2
        A_yy = a_par * s2 + a_perp * c2

        n = M * M
        L = np.zeros((n, n))
        for i in range(M):
            for j in range(M):
                u = i * M + j
                if j + 1 < M:
                    v = i * M + j + 1
                    wgt = A_xx / h**2
                    L[u, u] += wgt
                    L[v, v] += wgt
                    L[u, v] -= wgt
                    L[v, u] -= wgt
                if i + 1 < M:
                    v = (i + 1) * M + j
                    wgt = A_yy / h**2
                    L[u, u] += wgt
                    L[v, v] += wgt
                    L[u, v] -= wgt
                    L[v, u] -= wgt
        self.S = sla.solve(np.eye(n) + self.spec.ell**2 * L, np.eye(n), assume_a="pos")

    def _build_bcs(self) -> None:
        M = self.M
        g = np.arange(M) * self.h
        X, Y = np.meshgrid(g, g, indexing="xy")
        self.X, self.Y = X, Y
        eps = self.spec.eps_stretch

        fixed = np.zeros(self.ndof, dtype=bool)
        values = np.zeros(self.ndof)
        for i in range(M):
            for j in range(M):
                if i in (0, M - 1) or j in (0, M - 1):
                    n = i * M + j
                    # in-plane: prescribed prestrain (removes membrane rigid modes)
                    fixed[6 * n + 0] = True
                    values[6 * n + 0] = eps * (X[i, j] - 0.5)
                    fixed[6 * n + 1] = True
                    values[6 * n + 1] = eps * (Y[i, j] - 0.5)
                    # transverse: simply supported (w = 0, rotations free)
                    fixed[6 * n + 2] = True
                    values[6 * n + 2] = 0.0
        self.fixed = fixed
        self.fixed_values = values
        self.free = np.flatnonzero(~fixed)

        # ---- observation / contact domain: the interior nodes.
        # Loads applied *on* the supported boundary are inert (their ``w`` dof is
        # constrained), so a kernel built over the whole grid has exactly-zero
        # columns there.  Those columns are a free direction of the downstream LP
        # -- ``max sum p`` subject to ``0 <= G0 p <= q_ub`` is then unbounded,
        # because the price of adding load on an inert node is zero.  Physically
        # there is no contact on the support either, so the observed patch is the
        # interior; the boundary element ring is the specimen's supported edge.
        o, off = self.M_obs, self.obs_off
        ii = np.arange(off, off + o)
        self.obs_nodes = (ii[:, None] * M + ii[None, :]).ravel()
        self.obs_xy = (X[np.ix_(ii, ii)].ravel(), Y[np.ix_(ii, ii)].ravel())
        self.p_index = self.NDOF * self.obs_nodes + 2
        self.n_obs = int(self.obs_nodes.size)

    # --------------------------------------------------------------- assembly
    def _strain_curvature(self, qe: np.ndarray, linear: bool = False):
        """Strain ``E``, its derivative rows ``B = dE/dq`` and curvature change.

        The quadratic part of the strain enters the *energy* with a factor 1/2
        (``E_xx = ... + 1/2 w_x^2``) while its derivative enters the residual
        without it (``d(1/2 w_x^2)/dq = w_x dw_x/dq``).  Keeping the two apart is
        what makes the analytic tangent exact -- conflating them doubles the
        geometric stiffness (checked against a finite-difference tangent).
        """
        wx = np.einsum("egi,ei->eg", self.Wx, qe)
        wy = np.einsum("egi,ei->eg", self.Wy, qe)

        Bq = np.zeros((self.n_elem, 4, 3, 24))
        Bq[:, :, 0, :] = wx[:, :, None] * self.Wx
        Bq[:, :, 1, :] = wy[:, :, None] * self.Wy
        Bq[:, :, 2, :] = wx[:, :, None] * self.Wy + wy[:, :, None] * self.Wx

        B = self.B_lin + self.B_b0 + Bq
        B_eps = (self.B_lin + self.B_b0) if linear else (B - 0.5 * Bq)
        E = np.einsum("egpi,ei->egp", B_eps, qe)  # (ne, 4, 3)
        kap = np.einsum("egpi,ei->egp", self.B_k, qe)
        return B, E, kap, wx, wy

    def assemble(self, q: np.ndarray, p: Optional[np.ndarray] = None,
                 tangent: bool = True):
        """Residual (and optionally tangent) of the total potential energy."""
        spec = self.spec
        h2 = self.h * self.h
        wgp = np.array([_GW[g % 2] * _GW[g // 2] for g in range(4)])
        qe = q[self.elem_dofs]  # (ne, 24)

        B, E, kap, wx, wy = self._strain_curvature(qe)
        Sig = np.einsum("pq,egq->egp", self.C, E)  # stress in strain units (ne,4,3)

        # ---------------- residual: membrane (t * B^T C E) + bending (Bk^T D kappa)
        r = spec.thickness * h2 * np.einsum("g,egp,egpi->ei", wgp, Sig, B)
        Dkap = np.einsum("pq,egq->egp", self.D, kap)
        r += h2 * np.einsum("g,egp,egpi->ei", wgp, Dkap, self.B_k)

        r_full = np.zeros(self.ndof)
        np.add.at(r_full, self.elem_dofs.ravel(), r.ravel())
        if p is not None:
            r_full[self.p_index] -= p

        if not tangent:
            return r_full, None

        # ---------------- material stiffness (t * B^T C B)
        CB = np.einsum("pq,egqi->egpi", self.C, B)  # (ne,4,3,24)
        K_loc = spec.thickness * h2 * np.einsum("g,egpi,egpj->eij", wgp, CB, B)

        # ---------------- geometric stiffness (stress x (grad w)(grad w))
        s11 = spec.thickness * Sig[:, :, 0]
        s22 = spec.thickness * Sig[:, :, 1]
        s12 = spec.thickness * Sig[:, :, 2]
        geo = (s11[:, :, None, None] * np.einsum("egi,egj->egij", self.Wx, self.Wx)
               + s22[:, :, None, None] * np.einsum("egi,egj->egij", self.Wy, self.Wy)
               + s12[:, :, None, None] * (np.einsum("egi,egj->egij", self.Wx, self.Wy)
                                          + np.einsum("egi,egj->egij", self.Wy, self.Wx)))
        K_loc = K_loc + h2 * np.einsum("g,egij->eij", wgp, geo)

        # ---------------- bending stiffness (Bk^T D Bk)
        DB = np.einsum("pq,egqi->egpi", self.D, self.B_k)
        K_loc = K_loc + h2 * np.einsum("g,egpi,egpj->eij", wgp, DB, self.B_k)

        K = np.zeros((self.ndof, self.ndof))
        for e in range(self.n_elem):
            dofs = self.elem_dofs[e]
            K[np.ix_(dofs, dofs)] += K_loc[e]
        return r_full, K

    # ------------------------------------------------------------------- solve
    def linear_stiffness(self) -> np.ndarray:
        """Tangent at ``q = 0`` (flat, unstressed): the linear elastic operator."""
        _, K = self.assemble(np.zeros(self.ndof), None, tangent=True)
        return K

    def solve(self, p: np.ndarray, q0: Optional[np.ndarray] = None) -> ShellSolution:
        """Newton--Raphson with load continuation.

        The tangent is analytic (verified against a finite-difference tangent to
        ``1e-7`` relative), so each load step converges quadratically in 3--5
        iterations.  A backtracking line search guards the deep nonlinear regime
        without abandoning Newton once it is in its quadratic basin.
        """
        spec = self.spec
        p = np.asarray(p, dtype=float)
        if p.shape != (self.n_obs,):
            raise ValueError(f"load must be ({self.n_obs},), i.e. on the observation grid")
        q = np.zeros(self.ndof) if q0 is None else q0.copy()
        q[self.fixed] = self.fixed_values[self.fixed]

        free = self.free
        steps = max(1, int(spec.load_steps))
        newton_iters = 0
        res = np.inf
        for s in range(1, steps + 1):
            lam = s / steps
            pstep = lam * p
            res_ref = None
            for _ in range(spec.newton_max):
                r, K = self.assemble(q, pstep, tangent=True)
                res = float(np.linalg.norm(r[free]))
                if res_ref is None:
                    res_ref = max(res, 1e-300)
                # relative convergence: the residual is itself proportional to
                # the load, so an absolute threshold would be scale dependent
                if res <= spec.newton_tol * res_ref:
                    break
                Kff = K[np.ix_(free, free)]
                try:
                    dq = sla.solve(Kff, -r[free], assume_a="pos")
                except (np.linalg.LinAlgError, sla.LinAlgError):
                    dq = np.linalg.lstsq(Kff, -r[free], rcond=None)[0]
                # Undamped Newton is the default (the residual of a quadratic
                # functional may legitimately grow on the first step); damping is
                # only engaged when the step *diverges* relative to the load-step
                # reference, which is what load continuation is there for.
                alpha = 1.0
                for _bt in range(8):
                    trial = q.copy()
                    trial[free] += alpha * dq
                    rt, _ = self.assemble(trial, pstep, tangent=False)
                    if np.linalg.norm(rt[free]) <= 10.0 * res_ref or alpha < 1.0 / 256.0:
                        break
                    alpha *= 0.5
                q[free] += alpha * dq
                newton_iters += 1

        r, _ = self.assemble(q, p, tangent=False)
        res = float(np.linalg.norm(r[free]))
        return ShellSolution(q=q, p=p, iterations=newton_iters, residual=res,
                             converged=bool(res <= 1e-6 * max(float(np.linalg.norm(p)), 1e-300)))

    # -------------------------------------------------------------- observation
    def _nodal_gp_values(self, per_gp: np.ndarray) -> np.ndarray:
        """Lump Gauss-point values to nodes (area-weighted averaging).

        The averaging operator is built once in :meth:`_build_lumping` and applied
        as a single ``(n_nodes, n_elem*4)`` contraction, so the observation map is
        cheap enough to call per kernel column.
        """
        if not hasattr(self, "_lump"):
            self._build_lumping()
        flat = per_gp.reshape(-1, per_gp.shape[-1])
        return (self._lump @ flat) / self._lump_wgt[:, None]

    def _build_lumping(self) -> None:
        wgp = np.array([_GW[g % 2] * _GW[g // 2] for g in range(4)])
        A = np.zeros((self.n_nodes, self.n_elem * 4))
        for e in range(self.n_elem):
            for c in range(4):
                A[self.conn[e, c], 4 * e + c] = 1.0
        self._lump = A * np.tile(wgp, self.n_elem)[None, :]
        self._lump_wgt = A.sum(axis=1)

    def strain_curvature_fields(self, q: np.ndarray, linear: bool = False):
        """Nodal ``E`` (M,M,3) and curvature change ``kappa`` (M,M,3).

        ``linear=True`` drops the quadratic (large-deflection) part of the strain,
        which is what the *linearised* observation used for kernel calibration
        must do: at a unit calibration load the quadratic term would otherwise
        dominate and destroy the linearity the kernel is supposed to describe.
        """
        qe = q[self.elem_dofs]
        _, E, kap, _, _ = self._strain_curvature(qe, linear=linear)
        M = self.M
        En = self._nodal_gp_values(E).reshape(M, M, 3)
        Kn = self._nodal_gp_values(kap).reshape(M, M, 3)
        return En, Kn

    def parallel_strain(self, q: np.ndarray, linear: bool = False) -> np.ndarray:
        """Exact parallel-surface strain ``E^(zeta)`` as ``(M, M, 3)``.

        ``E^(zeta) = E - zeta b + 1/2 zeta^2 b b`` with ``b = b0 + kappa``;
        the components are ``(11, 12, 22)`` of a symmetric 2x2 tensor.
        """
        E, kap = self.strain_curvature_fields(q, linear=linear)
        z = self.spec.zeta
        b11 = self.b0[0] + kap[..., 0]
        b12 = self.b0[1] + kap[..., 2]
        b22 = self.b0[2] + kap[..., 1]
        # b @ b in mixed components (small-slope: b_a^g b_gb ~ b_ag b_gb)
        bb11 = b11 * b11 + b12 * b12
        bb12 = b12 * (b11 + b22)
        bb22 = b12 * b12 + b22 * b22
        out = np.empty_like(E)
        out[..., 0] = E[..., 0] - z * b11 + 0.5 * z * z * bb11
        out[..., 1] = E[..., 1] - z * b12 + 0.5 * z * z * bb12
        out[..., 2] = E[..., 2] - z * b22 + 0.5 * z * z * bb22
        return out

    def tensor_increment(self, sol: ShellSolution, diffuse: bool = True,
                         linear: bool = False) -> np.ndarray:
        """``Delta Y = E^(zeta)|loaded - E^(zeta)|unloaded`` on the observation
        grid, as ``(M_obs, M_obs, 3)``.

        The unloaded state is *not* the flat state: a curved reference
        configuration already carries ``-zeta b0 + 1/2 zeta^2 b0 b0`` at the
        offset surface.  Taking the increment removes it exactly, so the
        reported tensor is the change caused by the load -- which is what a
        differential measurement delivers and what makes ``q(p=0) = 0``.

        The nonlocal smoothing runs on the *full* grid (it needs the boundary
        layer to do anything) and the interior is extracted afterwards, so the
        observed patch is exactly the contact domain.
        """
        Y = self.parallel_strain(sol.q, linear=linear) - self.parallel_strain(
            np.zeros(self.ndof), linear=linear)
        if diffuse:
            M, S = self.M, self.S
            Y = np.stack([(S @ Y[..., k].reshape(-1)).reshape(M, M) for k in range(3)], axis=-1)
        off, o = self.obs_off, self.M_obs
        return Y[off:off + o, off:off + o]

    def observe(self, sol: ShellSolution, diffuse: bool = True,
                linear: bool = False, rectify: bool = True) -> np.ndarray:
        """Peak parallel-surface strain ``q`` of the increment, ``(M_obs, M_obs)``.

        ``rectify=True`` (the physical read-out) reports ``max(0, lam_max)``: a
        compliance read-out cannot go negative, and ``q = 0`` when the specimen is
        unloaded.

        ``rectify=False`` reports the **signed** peak strain, which is what the
        linear kernel needs in order to superpose: ``max(0, .)`` is not linear,
        so columns assembled from rectified responses do not add up.  The
        rectification is not lost either way -- module 1's projection of ``Q_tot``
        onto ``[0, inf)`` is where a non-negative amplitude belongs.
        """
        Y = self.tensor_increment(sol, diffuse=diffuse, linear=linear)
        lam = np.linalg.eigvalsh(np.stack([
            np.stack([Y[..., 0], Y[..., 1]], axis=-1),
            np.stack([Y[..., 1], Y[..., 2]], axis=-1),
        ], axis=-2))
        peak = lam[..., 1]
        return np.clip(peak, 0.0, None) if rectify else peak

    # ------------------------------------------------------- linear calibration
    def compliance_kernel(self, load_scale: float = 1.0,
                          rectify: bool = False) -> np.ndarray:
        """``G0``: ``dq/dp`` at zero load on **this** geometry, over the contact
        grid -- shape ``(n_obs, n_obs)``.

        One shared linear factorisation (the tangent at ``q = 0``, which includes
        the shallow-shell ``-b0 w`` coupling, i.e. the correct linear stiffness of
        the *curved* specimen), one back-substitution per column, and the
        linearised peak strain.  ``load_scale`` only conditions the finite
        difference: the column is divided by it, so ``G0`` is the derivative in
        absolute load units.

        ``rectify=False`` keeps the signed response, which is the only choice for
        which the *linear model superposes*: ``G0 p`` then equals the peak of the
        linear solution field to machine precision.  ``rectify=True`` clips every
        column at zero first -- needed if the downstream module insists on
        ``G0 >= 0``, but it costs superposition and therefore has to be paid for
        out of ``delta_tot``.

        Columns are taken over the contact grid only: a load on a supported
        boundary node is inert and would contribute an all-zero column, i.e. a
        free direction of the downstream LP.

        No test sample ever contributes to this matrix: it is built from the
        regime's clean/nominal frame only.
        """
        free = self.free
        Kff = self.linear_stiffness()[np.ix_(free, free)]
        inv = sla.solve(Kff, np.eye(len(free)), assume_a="pos")

        n, s = self.n_obs, float(load_scale)
        G0 = np.zeros((n, n))
        for k in range(n):
            f = np.zeros(self.ndof)
            f[self.p_index[k]] = s
            qcol = np.zeros(self.ndof)
            qcol[free] = inv @ f[free]
            sol = ShellSolution(q=qcol, p=np.zeros(n), iterations=0, residual=0.0, converged=True)
            G0[:, k] = self.observe(sol, diffuse=True, linear=True,
                                    rectify=rectify).reshape(-1) / s
        return G0
