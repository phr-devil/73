"""Quadratic (27-node Lagrange) 3D solid hyperelastic bilayer FEM.

Companion to :mod:`benchmarks.fem3d.solid_fem`.  The 8-node Q1 hex of that
module locks under the local indentation / bending of the soft skin layer: a
5 % change survives both in-plane and through-thickness refinement at practical
mesh sizes.  This module implements the same physical problem with the
tensor-product **27-node quadratic Lagrange hexahedron** (Q2, 3x3x3 Gauss
integration), which removes the locking error and reaches < 1 % mesh
convergence on coarse/medium/fine meshes.

Everything else is identical in spirit and independent of ``gcglobal`` and of
the shallow-shell models of the earlier benchmarks:

* total-Lagrangian finite strain, compressible Neo-Hookean hyperelasticity for
  both layers (stiff backing ``E_b``, soft sensing skin ``E_s`` with real 3D
  Poisson effect and through-thickness shear);
* bottom-face large-deflection Kirchhoff-type bending displacement boundary
  plus optional in-plane prestretch;
* smooth Gaussian normal traction patches on the fixed 8x8 contact grid, with
  consistent nodal forces whose total is exactly ``sum(p)``;
* observation of the in-plane ``2 x 2`` block of the exact 3D Green--Lagrange
  strain tensor at the skin Gauss points, projected to the fixed sensor grid;
* exact linearised tangent kernel ``G0 = dq/dp`` and Newton--Raphson with
  backtracking line search.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .solid_fem import SolidSolution, bending_displacement_field, inplane_principal

__all__ = ["SolidSpecQ2", "SolidFEMQ2", "SolidSolution"]

_T1 = np.array([-1.0, 0.0, 1.0])
_GP1 = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
_GW1 = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])


def _lag(t, k):
    """1D quadratic Lagrange basis, ``k = 0,1,2`` <-> nodes ``-1,0,+1``."""
    if k == 0:
        return 0.5 * t * (t - 1.0)
    if k == 1:
        return 1.0 - t * t
    return 0.5 * t * (t + 1.0)


def _dlag(t, k):
    if k == 0:
        return t - 0.5
    if k == 1:
        return -2.0 * t
    return t + 0.5


def _lag_vec(t, k):
    t = np.asarray(t, dtype=float)
    if k == 0:
        return 0.5 * t * (t - 1.0)
    if k == 1:
        return 1.0 - t * t
    return 0.5 * t * (t + 1.0)


def _shape_27(px: float, py: float, pz: float):
    """Values and reference derivatives of the 27 Q2 shape functions at a GP."""
    vals = np.empty(27, dtype=float)
    dN = np.empty((27, 3), dtype=float)
    for kz in range(3):
        for ky in range(3):
            for kx in range(3):
                a = 9 * kz + 3 * ky + kx
                lx, ly, lz = _lag(px, kx), _lag(py, ky), _lag(pz, kz)
                vals[a] = lx * ly * lz
                dN[a, 0] = _dlag(px, kx) * ly * lz
                dN[a, 1] = lx * _dlag(py, ky) * lz
                dN[a, 2] = lx * ly * _dlag(pz, kz)
    return vals, dN


def _extrap_3d() -> np.ndarray:
    """(27 nodes, 27 GPs) interpolation/extrapolation matrix for Q2."""
    Lgp = np.empty((3, 3), dtype=float)
    for g in range(3):
        for k in range(3):
            Lgp[g, k] = _lag(_GP1[g], k)
    M1 = np.linalg.inv(Lgp)
    return np.kron(M1, np.kron(M1, M1))


_M_GP2NODE = _extrap_3d()


@dataclass
class SolidSpecQ2:
    """Specimen and solver parameters of the quadratic 3D solid model."""

    nx: int = 6          # number of Q2 elements in x (and y)
    ny: int = 6
    t_back: float = 0.04
    nz_back: int = 1
    E_back: float = 100.0
    nu_back: float = 0.30
    t_skin: float = 0.12
    nz_skin: int = 2
    E_skin: float = 1.0
    nu_skin: float = 0.35
    symmetric_bilayer: bool = False
    load_basis_sigma: float = 0.10
    newton_tol: float = 1.0e-8
    newton_max: int = 25
    n_bend_steps: int = 3
    n_load_steps: int = 3


class SolidFEMQ2:
    """Structured 27-node quadratic hex hyperelastic solid, total Lagrangian."""

    def __init__(self, spec: SolidSpecQ2):
        self.spec = spec
        self.nx, self.ny = int(spec.nx), int(spec.ny)
        self._build_mesh()
        self._build_dofs()
        self._build_gauss_data()

    # ------------------------------------------------------------------ mesh
    def _build_mesh(self) -> None:
        s = self.spec
        xs = np.linspace(0.0, 1.0, 2 * self.nx + 1)
        ys = np.linspace(0.0, 1.0, 2 * self.ny + 1)
        # z layers as (thickness, n_elements, material id)
        if s.symmetric_bilayer:
            layers = [(s.t_skin, s.nz_skin, 1),
                      (s.t_back, s.nz_back, 0),
                      (s.t_skin, s.nz_skin, 1)]
            total = 2.0 * s.t_skin + s.t_back
            zcur = -0.5 * total
        else:
            layers = [(s.t_back, s.nz_back, 0), (s.t_skin, s.nz_skin, 1)]
            zcur = -s.t_back
        zs = [zcur]
        layer_of_zelem: List[int] = []
        plane_marks = [0]  # node-plane index at the start of every layer
        for thickness, ne, lid in layers:
            h = thickness / ne
            for _ in range(ne):
                zs.append(zs[-1] + 0.5 * h)
                zs.append(zs[-1] + 0.5 * h)
                layer_of_zelem.append(lid)
            plane_marks.append(len(zs) - 1)
        self.xs, self.ys = xs, ys
        self.zs = np.asarray(zs, dtype=float)
        self.z_layer = np.asarray(layer_of_zelem, dtype=int)
        self.plane_marks = plane_marks
        self.nx_n, self.ny_n, self.nz_n = xs.size, ys.size, self.zs.size
        self.nex, self.ney, self.nez = self.nx, self.ny, self.z_layer.size
        self.n_nodes = self.nx_n * self.ny_n * self.nz_n
        self.n_elems = self.nex * self.ney * self.nez
        self.z_mid = 0.5 * (self.zs[0] + self.zs[-1])

        I, J, K = np.meshgrid(np.arange(self.nx_n), np.arange(self.ny_n),
                              np.arange(self.nz_n), indexing="ij")
        # careful: meshgrid(..., indexing='ij') gives I varying axis0; we want
        # node_ijk columns (i, j, k) with i fastest in node id
        K, J, I = np.meshgrid(np.arange(self.nz_n), np.arange(self.ny_n),
                              np.arange(self.nx_n), indexing="ij")
        self.node_ijk = np.stack([I.ravel(), J.ravel(), K.ravel()], axis=1)
        self.X = np.empty((self.n_nodes, 3), dtype=float)
        self.X[:, 0] = xs[I.ravel()]
        self.X[:, 1] = ys[J.ravel()]
        self.X[:, 2] = self.zs[K.ravel()]

        conn = []
        hx, hy, hz, lay = [], [], [], []
        for ez in range(self.nez):
            for ey in range(self.ney):
                for ex in range(self.nex):
                    nds = []
                    for kz in range(3):
                        for ky in range(3):
                            for kx in range(3):
                                nds.append(((2 * ez + kz) * self.ny_n + (2 * ey + ky))
                                           * self.nx_n + (2 * ex + kx))
                    conn.append(nds)
                    hx.append(xs[2 * ex + 2] - xs[2 * ex])
                    hy.append(ys[2 * ey + 2] - ys[2 * ey])
                    hz.append(self.zs[2 * ez + 2] - self.zs[2 * ez])
                    lay.append(self.z_layer[ez])
        self.conn = np.asarray(conn, dtype=np.int64)
        self.elem_hx = np.asarray(hx, dtype=float)
        self.elem_hy = np.asarray(hy, dtype=float)
        self.elem_hz = np.asarray(hz, dtype=float)
        self.elem_vol = self.elem_hx * self.elem_hy * self.elem_hz
        self.elem_layer = np.asarray(lay, dtype=int)
        ez, ey, ex = np.meshgrid(np.arange(self.nez), np.arange(self.ney),
                                 np.arange(self.nex), indexing="ij")
        self.elem_ijk = np.stack([ex.ravel(), ey.ravel(), ez.ravel()], axis=1)

        E = np.where(self.elem_layer == 1, self.spec.E_skin, self.spec.E_back)
        nu = np.where(self.elem_layer == 1, self.spec.nu_skin, self.spec.nu_back)
        self.elem_mu = E / (2.0 * (1.0 + nu))
        self.elem_lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

        self.bottom_nodes = np.flatnonzero(self.node_ijk[:, 2] == 0)
        self.top_nodes = np.flatnonzero(self.node_ijk[:, 2] == self.nz_n - 1)

        # fixed contact/sensor grid
        self.M_contact = 8
        g = np.arange(1, self.M_contact + 1) / float(self.M_contact + 1)
        Xc, Yc = np.meshgrid(g, g, indexing="xy")
        self.contact_xy = (Xc.ravel(), Yc.ravel())
        self._build_load_basis()

    def _plane_index(self, plane) -> int:
        if isinstance(plane, (int, np.integer)):
            k = int(plane)
        elif plane == "top":
            k = self.nz_n - 1
        elif plane == "bottom":
            k = 0
        elif plane == "interface":
            # interface below the last (top) skin layer
            k = self.plane_marks[-2]
        elif plane == "interface_lower":
            k = self.plane_marks[1]
        else:
            raise ValueError(f"unknown observation plane {plane!r}")
        if not (0 <= k < self.nz_n):
            raise ValueError("plane index out of range")
        return k

    # ------------------------------------------------------------ load basis
    def _build_load_basis(self) -> None:
        """Consistent nodal forces of the 64 smooth Gaussian traction patches.

        The Gaussian traction is integrated with a composite 8x8 Gauss rule per
        top-face element: a 3x3 rule per element resolves ``sigma = 0.14`` only
        at ``O(h^2)``, which would make the *applied load itself* mesh-dependent
        and contaminate the mesh-convergence study.
        """
        M = self.M_contact
        Kc = M * M
        ell = float(self.spec.load_basis_sigma)
        xk, yk = self.contact_xy
        top_ez = self.nez - 1
        elems = np.flatnonzero(self.elem_ijk[:, 2] == top_ez)
        face_local = [18 + 3 * ky + kx for ky in range(3) for kx in range(3)]
        nodes = self.conn[elems][:, face_local]  # (n_face, 9)
        Xf = self.X[nodes]                       # (n_face, 9, 3)
        B = np.zeros((self.n_nodes, Kc), dtype=float)
        nsub = 4
        tq = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
        edges = np.linspace(-1.0, 1.0, nsub + 1)
        pts = [(0.5 * (a + b) + 0.5 * (b - a) * t, 0.5 * (b - a))
               for a, b in zip(edges[:-1], edges[1:]) for t in tq]
        area = self.elem_hx[elems] * self.elem_hy[elems] / 4.0
        for xi, wxi in pts:
            for eta, weta in pts:
                Nf = np.empty(9, dtype=float)
                for ky in range(3):
                    for kx in range(3):
                        Nf[3 * ky + kx] = _lag(xi, kx) * _lag(eta, ky)
                xgp = np.einsum("a,ea->e", Nf, Xf[:, :, 0])
                ygp = np.einsum("a,ea->e", Nf, Xf[:, :, 1])
                wgp = area * (wxi * weta)
                d2 = ((xgp[:, None] - xk[None, :]) ** 2
                      + (ygp[:, None] - yk[None, :]) ** 2)
                phi = np.exp(-d2 / (2.0 * ell * ell))
                for a in range(9):
                    np.add.at(B, nodes[:, a], (wgp * Nf[a])[:, None] * phi)
        B /= np.maximum(B.sum(axis=0, keepdims=True), 1e-300)
        self.load_basis = B

    def contact_force(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float).ravel()
        if p.size != self.M_contact * self.M_contact:
            raise ValueError(f"p must have length {self.M_contact ** 2}")
        f = np.zeros((self.n_nodes, 3), dtype=float)
        f[:, 2] = -(self.load_basis @ p)
        return f

    # ------------------------------------------------------------------ dofs
    def _build_dofs(self) -> None:
        self.edof = (3 * self.conn[:, :, None] + np.arange(3)[None, None, :]).reshape(
            self.n_elems, 81)
        self.ndof = 3 * self.n_nodes
        fixed = (3 * self.bottom_nodes[:, None] + np.arange(3)[None, :]).ravel()
        self.free_mask = np.ones(self.ndof, dtype=bool)
        self.free_mask[fixed] = False
        self.free_dofs = np.flatnonzero(self.free_mask)
        self.n_free = self.free_dofs.size
        self.fmap = -np.ones(self.ndof, dtype=np.int64)
        self.fmap[self.free_dofs] = np.arange(self.n_free)

    def _build_gauss_data(self) -> None:
        self.gauss_data: List[Tuple[np.ndarray, np.ndarray]] = []
        inv_hx = 2.0 / self.elem_hx
        inv_hy = 2.0 / self.elem_hy
        inv_hz = 2.0 / self.elem_hz
        dNref_all = []
        gw_all = []
        for pz in range(3):
            for py in range(3):
                for px in range(3):
                    _vals, dN = _shape_27(_GP1[px], _GP1[py], _GP1[pz])
                    dNdx = np.empty((self.n_elems, 27, 3), dtype=float)
                    dNdx[:, :, 0] = dN[:, 0][None, :] * inv_hx[:, None]
                    dNdx[:, :, 1] = dN[:, 1][None, :] * inv_hy[:, None]
                    dNdx[:, :, 2] = dN[:, 2][None, :] * inv_hz[:, None]
                    w = (self.elem_vol / 8.0) * (_GW1[px] * _GW1[py] * _GW1[pz])
                    self.gauss_data.append((dNdx, w))
                    dNref_all.append(dN)
                    gw_all.append(_GW1[px] * _GW1[py] * _GW1[pz])
        # batched (all Gauss points at once) copies used by ``_internal_force``
        self._dNdx_gp = np.stack([d for d, _ in self.gauss_data], axis=0)
        self._w_gp = np.stack([w for _, w in self.gauss_data], axis=0)
        dNref = np.asarray(dNref_all, dtype=float)
        gw = np.asarray(gw_all, dtype=float)
        self._invh2 = np.stack([inv_hx, inv_hy, inv_hz], axis=1) ** 2
        self._Tref = np.einsum("g,gaJ,gbJ->abJ", gw, dNref, dNref)
        # precompute sparse assembly maps (free-free blocks)
        R = np.broadcast_to(self.edof[:, :, None], (self.n_elems, 81, 81))
        C = np.broadcast_to(self.edof[:, None, :], (self.n_elems, 81, 81))
        keep = self.free_mask[R] & self.free_mask[C]
        self._keep = keep
        self._Rf = self.fmap[R[keep]]
        self._Cf = self.fmap[C[keep]]
        self._keep_idx = np.flatnonzero(keep)

    # -------------------------------------------------------------- assembly
    def deform_gradient(self, u: np.ndarray):
        I3 = np.eye(3)[None, :, :]
        for dNdx, w in self.gauss_data:
            ue = u[self.conn]
            F = np.einsum("eai,eaJ->eiJ", ue, dNdx, optimize=True) + I3
            yield F, dNdx, w

    def _internal_force(self, u: np.ndarray, need_tangent: bool = True):
        """Batched internal force and tangent (all 27 Gauss points at once).

        Equal to the GP-loop form to machine precision, but without the 27 large
        ``(n_elems, 81, 81)`` temporaries that dominated the runtime: the
        Gauss-point sum is contracted with two batched matrix products.
        """
        ne, ng = self.n_elems, self._dNdx_gp.shape[0]
        mu, lam = self.elem_mu, self.elem_lam
        dNdx = self._dNdx_gp                              # (ng, ne, 27, 3)
        I3 = np.eye(3)[None, None, :, :]
        ue = u[self.conn]                                 # (ne, 27, 3)
        F = np.einsum("eai,geaJ->egiJ", ue, dNdx, optimize=True) + I3
        detF = np.linalg.det(F)
        min_det = float(detF.min())
        f_int = np.zeros((self.n_nodes, 3), dtype=float)
        if not np.all(detF > 1e-12):
            return f_int, None, min_det
        Finv = np.linalg.inv(F)
        lnJ = np.log(detF)
        H = np.einsum("geaJ,egJi->egai", dNdx, Finv, optimize=True)
        FdN = np.einsum("egiK,geaK->egai", F, dNdx, optimize=True)
        w = self._w_gp.T                                  # (ne, ng)
        a = lam[:, None] * lnJ - mu[:, None]              # (ne, ng)
        r_e = np.einsum("eg,egai->eai", w,
                        mu[:, None, None, None] * FdN + a[:, :, None, None] * H)
        np.add.at(f_int, self.conn, r_e)
        if not need_tangent:
            return f_int, None, min_det
        V = H.reshape(ne, ng, 81)
        c3 = w * lam[:, None]
        c2 = w * (mu[:, None] - lam[:, None] * lnJ)
        A3 = np.sqrt(c3)[:, :, None] * V
        K3 = np.matmul(A3.transpose(0, 2, 1), A3)         # (ne, 81, 81)
        A2 = np.sqrt(c2)[:, :, None] * V
        B = np.matmul(A2.transpose(0, 2, 1), A2)
        K2 = B.reshape(ne, 27, 3, 27, 3).transpose(0, 1, 4, 3, 2).reshape(ne, 81, 81)
        Dsum = (self.elem_vol / 8.0)[:, None, None] * np.einsum(
            "abJ,eJ->eab", self._Tref, self._invh2, optimize=True)
        K1 = np.zeros((ne, 27, 3, 27, 3), dtype=float)
        E1 = mu[:, None, None] * Dsum
        for _i in range(3):
            K1[:, :, _i, :, _i] = E1
        K_e = K3 + K2 + K1.reshape(ne, 81, 81)
        return f_int, K_e, min_det

    def _sparse_stiffness(self, K_e: np.ndarray) -> sp.csr_matrix:
        vals = K_e.reshape(-1)[self._keep_idx]
        K = sp.coo_matrix((vals, (self._Rf, self._Cf)),
                          shape=(self.n_free, self.n_free)).tocsr()
        K.sum_duplicates()
        return K

    def residual_norm(self, u: np.ndarray, f_ext: np.ndarray):
        f_int, _, min_det = self._internal_force(u, need_tangent=False)
        R = (f_int - f_ext).reshape(-1)[self.free_dofs]
        return float(np.linalg.norm(R)), f_int, min_det

    def _newton(self, u: np.ndarray, f_ext: np.ndarray, u_bc_bottom: np.ndarray):
        s = self.spec
        tol, max_iter = s.newton_tol, s.newton_max
        u = u.copy()
        u[self.bottom_nodes] = u_bc_bottom
        f_scale = 1.0 + float(np.linalg.norm(f_ext))
        res = np.inf
        converged = False
        it = 0
        for it in range(1, max_iter + 1):
            f_int, K_e, min_det = self._internal_force(u, need_tangent=True)
            if K_e is None:
                break
            R = (f_int - f_ext).reshape(-1)[self.free_dofs]
            res = float(np.linalg.norm(R))
            if res <= tol * f_scale:
                converged = True
                break
            K = self._sparse_stiffness(K_e)
            try:
                lu = spla.splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A")
                du = lu.solve(-R)
            except Exception:
                break
            if not np.all(np.isfinite(du)):
                break
            alpha = 1.0
            accepted = False
            for _ in range(14):
                u_try = u.copy()
                u_try.reshape(-1)[self.free_dofs] += alpha * du
                r_try, _, md_try = self.residual_norm(u_try, f_ext)
                if md_try > 1e-10 and np.isfinite(r_try) and (
                        r_try <= (1.0 - 1e-4 * alpha) * res or r_try <= tol * f_scale):
                    u = u_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                if np.isfinite(r_try):
                    u = u_try
                break
        f_int, _, min_det = self._internal_force(u, need_tangent=False)
        return u, f_int, it, res, converged, min_det

    # ----------------------------------------------------------------- solve
    def solve(self, u_bc_bottom: np.ndarray, f_ext: np.ndarray,
              u0: Optional[np.ndarray] = None, n_steps: Optional[int] = None,
              ramp_boundary: bool = True) -> SolidSolution:
        if n_steps is None:
            n_steps = max(1, int(self.spec.n_load_steps))
        ramp_from_zero = u0 is None
        if u0 is None:
            u = np.zeros((self.n_nodes, 3), dtype=float)
            u_prev_bc = np.zeros_like(u_bc_bottom)
        else:
            u = u0.copy()
            u_prev_bc = u[self.bottom_nodes].copy()
            u[self.bottom_nodes] = u_prev_bc
        tot_it = 0
        res = np.inf
        conv = False
        min_det = 1.0
        for step in range(1, n_steps + 1):
            frac = step / float(n_steps)
            bc_s = (u_prev_bc + frac * (u_bc_bottom - u_prev_bc)
                    if ramp_boundary else u_bc_bottom)
            f_s = frac * f_ext
            if ramp_from_zero:
                # vertical extension of the bottom data as smooth initial guess
                grid = np.zeros((self.ny_n, self.nx_n, 3), dtype=float)
                grid[self.node_ijk[self.bottom_nodes, 1],
                     self.node_ijk[self.bottom_nodes, 0]] = bc_s
                u = grid[self.node_ijk[:, 1], self.node_ijk[:, 0]].copy()
                u[self.bottom_nodes] = bc_s
            u, f_int, it, res, conv, min_det = self._newton(u, f_s, bc_s)
            tot_it += it
            if not conv:
                break
        f_int, _, min_det = self._internal_force(u, need_tangent=False)
        bottom_reaction = f_int[self.bottom_nodes].sum(axis=0)
        top_applied = f_ext.sum(axis=0)
        return SolidSolution(
            u=u, f_int=f_int, f_ext=f_ext, iterations=tot_it, residual=float(res),
            converged=bool(conv), bottom_reaction=bottom_reaction,
            top_applied=top_applied, min_detF=float(min_det),
        )

    # ------------------------------------------------------- strain & observe
    def _gp_inplane_strain(self, u: np.ndarray) -> np.ndarray:
        out = np.empty((self.n_elems, 27, 3), dtype=float)
        for igp, (F, _, _) in enumerate(self.deform_gradient(u)):
            F11, F12 = F[:, 0, 0], F[:, 0, 1]
            F21, F22 = F[:, 1, 0], F[:, 1, 1]
            F31, F32 = F[:, 2, 0], F[:, 2, 1]
            out[:, igp, 0] = 0.5 * (F11 * F11 + F21 * F21 + F31 * F31 - 1.0)
            out[:, igp, 1] = 0.5 * (F11 * F12 + F21 * F22 + F31 * F32)
            out[:, igp, 2] = 0.5 * (F12 * F12 + F22 * F22 + F32 * F32 - 1.0)
        return out

    def _plane_elements(self, k: int) -> np.ndarray:
        if k == 0:
            mask = self.elem_ijk[:, 2] == 0
        elif k == self.nz_n - 1:
            mask = self.elem_ijk[:, 2] == self.nez - 1
        else:
            ez_lo = np.flatnonzero(self.elem_ijk[:, 2] == (k - 1) // 2)
            # element planes: node plane k touches element ez whose 2*ez..2*ez+2 spans k
            mask = np.zeros(self.n_elems, dtype=bool)
            for ez in range(self.nez):
                if 2 * ez <= k <= 2 * ez + 2:
                    mask |= self.elem_ijk[:, 2] == ez
            if np.any(mask & (self.elem_layer == 1)):
                mask = mask & (self.elem_layer == 1)
        return np.flatnonzero(mask)

    def surface_nodal_strain(self, u: np.ndarray, plane="top") -> np.ndarray:
        k = self._plane_index(plane)
        E_gp = self._gp_inplane_strain(u)
        elems = self._plane_elements(k)
        vals = np.einsum("ap,epc->eac", _M_GP2NODE, E_gp[elems])
        acc = np.zeros((self.n_nodes, 3), dtype=float)
        cnt = np.zeros(self.n_nodes, dtype=float)
        nodes = self.conn[elems]
        for a in range(27):
            np.add.at(acc, nodes[:, a], vals[:, a])
            np.add.at(cnt, nodes[:, a], 1.0)
        nodal = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
            self.nz_n, self.ny_n, self.nx_n, 3)
        return nodal[k]

    def interp_surface(self, nodal: np.ndarray, xy: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Quadratic interpolation of a plane field (ny_n, nx_n, 3) at points xy."""
        X = np.asarray(xy[0], dtype=float)
        Y = np.asarray(xy[1], dtype=float)
        ex = np.clip(np.floor(X * self.nex).astype(int), 0, self.nex - 1)
        ey = np.clip(np.floor(Y * self.ney).astype(int), 0, self.ney - 1)
        xc = 0.5 * (self.xs[2 * ex] + self.xs[2 * ex + 2])
        yc = 0.5 * (self.ys[2 * ey] + self.ys[2 * ey + 2])
        hx = self.xs[2 * ex + 2] - self.xs[2 * ex]
        hy = self.ys[2 * ey + 2] - self.ys[2 * ey]
        xi = 2.0 * (X - xc) / hx
        eta = 2.0 * (Y - yc) / hy
        out = np.zeros((X.size, 3), dtype=float)
        for ky in range(3):
            wy = _lag_vec(eta, ky)
            for kx in range(3):
                wx = _lag_vec(xi, kx)
                out += (wy * wx)[:, None] * nodal[2 * ey + ky, 2 * ex + kx]
        return out

    def observe(self, u: np.ndarray, u_ref: Optional[np.ndarray] = None,
                xy: Optional[Tuple[np.ndarray, np.ndarray]] = None, plane="top") -> np.ndarray:
        if xy is None:
            xy = self.contact_xy
        nodal = self.surface_nodal_strain(u, plane=plane)
        if u_ref is not None:
            nodal = nodal - self.surface_nodal_strain(u_ref, plane=plane)
        vals = self.interp_surface(nodal, xy)
        M = int(round(math.sqrt(vals.shape[0])))
        return vals.reshape(M, M, 3)

    # --------------------------------------------------------- linearisation
    def linearized_strain_response(self, u0: np.ndarray, f_ext_columns: np.ndarray,
                                   xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                                   plane="top") -> np.ndarray:
        if xy is None:
            xy = self.contact_xy
        Fcols = np.asarray(f_ext_columns, dtype=float)
        if Fcols.ndim == 2:
            Fcols = Fcols.reshape(self.n_nodes, 3, -1)
        K = Fcols.shape[2]
        _, K_e, _ = self._internal_force(u0, need_tangent=True)
        Kmat = self._sparse_stiffness(K_e)
        lu = spla.splu(Kmat.tocsc(), permc_spec="MMD_AT_PLUS_A")
        RHS = np.empty((self.n_free, K), dtype=float)
        for k in range(K):
            RHS[:, k] = Fcols[:, :, k].reshape(-1)[self.free_dofs]
        du_free = lu.solve(RHS)
        du_all = np.zeros((self.ndof, K), dtype=float)
        du_all[self.free_dofs] = du_free

        F0_list = [F for (F, _, _) in self.deform_gradient(u0)]
        k_plane = self._plane_index(plane)
        elems_obs = self._plane_elements(k_plane)
        nodes_obs = self.conn[elems_obs]
        n_sensor = np.asarray(xy[0]).size
        M = int(round(math.sqrt(n_sensor)))
        out = np.empty((K, n_sensor, 3), dtype=float)
        for k in range(K):
            uk = du_all[:, k].reshape(self.n_nodes, 3)
            E_gp = np.empty((self.n_elems, 27, 3), dtype=float)
            for igp, (dNdx, _) in enumerate(self.gauss_data):
                F0 = F0_list[igp]
                dF = np.einsum("eai,eaJ->eiJ", uk[self.conn], dNdx, optimize=True)
                dE11 = (dF[:, 0, 0] * F0[:, 0, 0] + dF[:, 1, 0] * F0[:, 1, 0]
                        + dF[:, 2, 0] * F0[:, 2, 0])
                dE12 = 0.5 * (dF[:, 0, 0] * F0[:, 0, 1] + dF[:, 1, 0] * F0[:, 1, 1]
                              + dF[:, 2, 0] * F0[:, 2, 1]
                              + F0[:, 0, 0] * dF[:, 0, 1] + F0[:, 1, 0] * dF[:, 1, 1]
                              + F0[:, 2, 0] * dF[:, 2, 1])
                dE22 = (dF[:, 0, 1] * F0[:, 0, 1] + dF[:, 1, 1] * F0[:, 1, 1]
                        + dF[:, 2, 1] * F0[:, 2, 1])
                E_gp[:, igp, 0] = dE11
                E_gp[:, igp, 1] = dE12
                E_gp[:, igp, 2] = dE22
            vals = np.einsum("ap,epc->eac", _M_GP2NODE, E_gp[elems_obs])
            acc = np.zeros((self.n_nodes, 3), dtype=float)
            cnt = np.zeros(self.n_nodes, dtype=float)
            for a in range(27):
                np.add.at(acc, nodes_obs[:, a], vals[:, a])
                np.add.at(cnt, nodes_obs[:, a], 1.0)
            nodal = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
                self.nz_n, self.ny_n, self.nx_n, 3)[k_plane]
            out[k] = self.interp_surface(nodal, xy)
        return out.reshape(K, M, M, 3)

    def compliance_kernel(self, u0: np.ndarray, unit_forces: Optional[np.ndarray] = None,
                          xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                          plane="top", rectify: bool = True) -> np.ndarray:
        if xy is None:
            xy = self.contact_xy
        if unit_forces is None:
            K = self.M_contact * self.M_contact
            unit_forces = np.zeros((self.n_nodes, 3, K), dtype=float)
            unit_forces[:, 2, :] = -self.load_basis
        dE = self.linearized_strain_response(u0, unit_forces, xy=xy, plane=plane)
        K = dE.shape[0]
        n_s = dE.shape[1] * dE.shape[2]
        G = np.empty((n_s, K), dtype=float)
        for k in range(K):
            Y = dE[k]
            lam = inplane_principal(Y[..., 0], Y[..., 1], Y[..., 2])[..., 1]
            G[:, k] = np.clip(lam, 0.0, None).reshape(-1) if rectify else lam.reshape(-1)
        return G
