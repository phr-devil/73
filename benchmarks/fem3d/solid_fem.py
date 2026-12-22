"""Independent 3D solid finite-strain hyperelastic bilayer FEM.

This module is the stage-3 physical target of Project 73.  It shares **nothing**
with ``gcglobal`` and **nothing** with the shallow-shell / Kirchhoff assumptions
of ``benchmarks.shell_fem`` / ``benchmarks.composite_skin_fem``: it is a
from-scratch total-Lagrangian 3D continuum solver.

Continuum model
---------------
Structured hexahedral mesh (Q1, 8-node), full 2x2x2 Gauss integration.  Two
bonded layers (or a symmetric three-layer sandwich when
``SolidSpec.symmetric_bilayer`` is set):

* **backing layer** -- stiff hyperelastic solid, ``E_b >> E_s``;
* **skin layer** -- soft compressible Neo-Hookean elastomer, ``E_s``, real 3D
  Poisson effect and through-thickness shear resolved by the 3D kinematics.

Both layers use the compressible Neo-Hookean potential

    Psi(F) = mu/2 (tr(F^T F) - 3) - mu ln J + lam/2 (ln J)^2 ,
    P = mu F - mu F^{-T} + lam ln J F^{-T} ,

with ``mu = E / (2 (1 + nu))``, ``lam = E nu / ((1 + nu)(1 - 2 nu))``.
The first Piola--Kirchhoff stress and its exact tangent are assembled with
vectorised numpy; equilibrium is solved by Newton--Raphson with a backtracking
line search on the free degrees of freedom (Dirichlet data live on the bottom
face only, all other faces are traction-free).

Boundary value problem (one specimen state)
-------------------------------------------
1. **background bending step** -- the *bottom* face of the backing is driven
   through a large-deflection Kirchhoff-type displacement field
   ``u_z = w0(x, y)``, ``u_x = -(z - z_m) w0_x``, ``u_y = -(z - z_m) w0_y``
   (plus an optional in-plane prestretch for regime C).  All other faces are
   free, so the 3D body finds its own equilibrium bent shape;
2. **contact step** -- prescribed normal nodal forces ``p`` on the top skin
   face (on the interior ``M x M`` contact grid) are applied, keeping the same
   bottom-face displacement.  Dead loads: the force vector is fixed in the
   reference configuration, so bottom reaction balances the applied top force
   exactly.

Observation
-----------
At every skin-layer Gauss point the exact 3D Green--Lagrange strain tensor
``E = 0.5 (F^T F - I)`` is computed.  Its in-plane ``2 x 2`` block
``(E_11, E_12, E_22)`` is extrapolated from the Gauss points of the topmost
skin element layer to the top surface nodes and bilinearly interpolated to the
``M x M`` sensor grid:

    Y = E_inplane(top surface; loaded) - E_inplane(top surface; pre-bent, p=0)

which is the incremental in-plane strain measured by the skin transducer.

A path change of the pre-bent state is linearised exactly for the calibrated
forward kernel ``G0 = dq/dp|_{p=0}`` (``q = max(0, lam_max(Y))``):
``dE = 0.5 (dF^T F0 + F0^T dF)``, one tangent factorisation, one back
substitution per contact node.

Everything here is deterministic and independent of the inverse solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "SolidSpec",
    "SolidSolution",
    "SolidFEM",
    "bending_displacement_field",
    "inplane_principal",
]

_GP1D = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)], dtype=float)
_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=float,
)
#: 2x2 extrapolation from the two 1D Gauss points to a node at s = +-1
_A_LO = np.array([(1.0 + 1.0 / np.sqrt(3.0)) / (2.0 / np.sqrt(3.0)),
                  (1.0 / np.sqrt(3.0) - 1.0) / (2.0 / np.sqrt(3.0))])
_A_HI = np.array([(1.0 / np.sqrt(3.0) - 1.0) / (2.0 / np.sqrt(3.0)),
                  (1.0 + 1.0 / np.sqrt(3.0)) / (2.0 / np.sqrt(3.0))])


def _gauss_shape(px: float, py: float, pz: float) -> np.ndarray:
    """Shape derivatives ``dN_a / d(xi, eta, zeta)`` at one Gauss point (8, 3)."""
    out = np.empty((8, 3), dtype=float)
    for a, (sx, sy, sz) in enumerate(_CORNERS):
        out[a, 0] = 0.125 * sx * (1.0 + sy * py) * (1.0 + sz * pz)
        out[a, 1] = 0.125 * sy * (1.0 + sx * px) * (1.0 + sz * pz)
        out[a, 2] = 0.125 * sz * (1.0 + sx * px) * (1.0 + sy * py)
    return out


def _extrapolation_matrix() -> np.ndarray:
    """(4, 8) map from 8 Gauss-point values to the 4 face corner nodes.

    The face is ``zeta = +1`` and the corners are ordered with local nodes
    4,5,6,7 (i.e. (-,-),(+,-),(+,+),(-,+) in (xi, eta)).
    """
    W = np.zeros((4, 8), dtype=float)
    corners_top = [(4, (-1, -1)), (5, (+1, -1)), (6, (+1, +1)), (7, (-1, +1))]
    for row, (_, (sx, sy)) in enumerate(corners_top):
        cx = _A_LO if sx < 0 else _A_HI
        cy = _A_LO if sy < 0 else _A_HI
        cz = _A_HI  # zeta = +1
        for kz in range(2):
            for ky in range(2):
                for kx in range(2):
                    gp = 4 * kz + 2 * ky + kx
                    W[row, gp] = cx[kx] * cy[ky] * cz[kz]
    return W


def _extrapolation_matrix_bottom() -> np.ndarray:
    """(4, 8) map from 8 Gauss-point values to the 4 *bottom* face nodes (0..3)."""
    W = np.zeros((4, 8), dtype=float)
    corners_bot = [(0, (-1, -1)), (1, (+1, -1)), (2, (+1, +1)), (3, (-1, +1))]
    for row, (_, (sx, sy)) in enumerate(corners_bot):
        cx = _A_LO if sx < 0 else _A_HI
        cy = _A_LO if sy < 0 else _A_HI
        cz = _A_LO  # zeta = -1
        for kz in range(2):
            for ky in range(2):
                for kx in range(2):
                    gp = 4 * kz + 2 * ky + kx
                    W[row, gp] = cx[kx] * cy[ky] * cz[kz]
    return W


_W_TOP = _extrapolation_matrix()
_W_BOT = _extrapolation_matrix_bottom()


def _extrapolation_all() -> np.ndarray:
    """(8, 8) map from the 8 Gauss values to all 8 element corner nodes."""
    W = np.zeros((8, 8), dtype=float)
    for row, (sx, sy, sz) in enumerate(_CORNERS):
        cx = _A_LO if sx < 0 else _A_HI
        cy = _A_LO if sy < 0 else _A_HI
        cz = _A_LO if sz < 0 else _A_HI
        for kz in range(2):
            for ky in range(2):
                for kx in range(2):
                    gp = 4 * kz + 2 * ky + kx
                    W[row, gp] = cx[kx] * cy[ky] * cz[kz]
    return W


_W_ALL = _extrapolation_all()


@dataclass
class SolidSpec:
    """Geometry, material and solver parameters of the 3D solid specimen."""

    nx: int = 10
    ny: int = 10
    #: backing layer (stiff, nearly inextensible relative to the skin)
    t_back: float = 0.02
    nz_back: int = 2
    E_back: float = 100.0
    nu_back: float = 0.30
    #: soft sensing skin layer
    t_skin: float = 0.04
    nz_skin: int = 3
    E_skin: float = 1.0
    nu_skin: float = 0.35
    #: symmetric sandwich (skin/back/skin) for the bilayer-differential channel
    symmetric_bilayer: bool = False
    #: width of the smooth Gaussian traction basis on the fixed contact grid
    load_basis_sigma: float = 0.06
    newton_tol: float = 1.0e-8
    newton_max: int = 25
    n_bend_steps: int = 3
    n_load_steps: int = 4


@dataclass
class SolidSolution:
    """One converged 3D equilibrium state."""

    u: np.ndarray                     # (n_nodes, 3) displacement
    f_int: np.ndarray                 # (n_nodes, 3) internal forces
    f_ext: np.ndarray                 # (n_nodes, 3) applied nodal forces
    iterations: int
    residual: float
    converged: bool
    bottom_reaction: np.ndarray       # (3,) total reaction on the bottom face
    top_applied: np.ndarray           # (3,) total applied force on the top face
    min_detF: float = 1.0

    @property
    def reaction_balance(self) -> float:
        """Relative force-balance residual ``|R_bottom + F_top| / |F_top|``."""
        ft = float(np.linalg.norm(self.top_applied))
        return float(np.linalg.norm(self.bottom_reaction + self.top_applied) / max(ft, 1e-30))


def inplane_principal(Y11: np.ndarray, Y12: np.ndarray, Y22: np.ndarray):
    """Eigenvalues (ascending) of the 2x2 symmetric tensor field."""
    T = np.empty(Y11.shape + (2, 2), dtype=float)
    T[..., 0, 0] = Y11
    T[..., 0, 1] = Y12
    T[..., 1, 0] = Y12
    T[..., 1, 1] = Y22
    return np.linalg.eigvalsh(T)


class SolidFEM:
    """Structured 3D Q1 hex hyperelastic solid, total Lagrangian."""

    def __init__(self, spec: SolidSpec):
        self.spec = spec
        self.nx, self.ny = int(spec.nx), int(spec.ny)
        self._build_mesh()
        self._build_reference()
        self._build_gauss_data()
        self.last_solve_info: Dict[str, float] = {}

    # ------------------------------------------------------------------ mesh
    def _build_mesh(self) -> None:
        s = self.spec
        xs = np.linspace(0.0, 1.0, self.nx + 1)
        ys = np.linspace(0.0, 1.0, self.ny + 1)
        if s.symmetric_bilayer:
            total = 2.0 * s.t_skin + s.t_back
            z0 = -0.5 * total
            zs = [z0]
            layer: List[int] = []
            for h, n, lid in ((s.t_skin, s.nz_skin, 1),
                              (s.t_back, s.nz_back, 0),
                              (s.t_skin, s.nz_skin, 1)):
                for k in range(n):
                    zs.append(zs[-1] + h / n)
                    layer.append(lid)
        else:
            zs = [-s.t_back]
            layer = []
            for k in range(s.nz_back):
                zs.append(zs[-1] + s.t_back / s.nz_back)
                layer.append(0)
            for k in range(s.nz_skin):
                zs.append(zs[-1] + s.t_skin / s.nz_skin)
                layer.append(1)
        self.xs = xs
        self.ys = ys
        self.zs = np.asarray(zs, dtype=float)
        self.z_layer = np.asarray(layer, dtype=int)  # per z-element
        self.nx_e, self.ny_e, self.nz_e = self.nx, self.ny, len(self.z_layer)
        self.n_nodes = (self.nx + 1) * (self.ny + 1) * (self.nz_e + 1)
        self.n_elems = self.nx * self.ny * self.nz_e
        self.x_min, self.x_max = 0.0, 1.0
        self.z_mid = 0.5 * (self.zs[0] + self.zs[-1])

        # node id = (k*(ny+1) + j)*(nx+1) + i
        def nid(i, j, k):
            return (k * (self.ny + 1) + j) * (self.nx + 1) + i

        # nodal coordinates
        K, J, I = np.meshgrid(np.arange(self.nz_e + 1), np.arange(self.ny + 1),
                              np.arange(self.nx + 1), indexing="ij")
        self.node_ijk = np.stack([I.ravel(), J.ravel(), K.ravel()], axis=1)
        self.X = np.empty((self.n_nodes, 3), dtype=float)
        self.X[:, 0] = xs[I.ravel()]
        self.X[:, 1] = ys[J.ravel()]
        self.X[:, 2] = self.zs[K.ravel()]

        # elements
        conn = []
        hx, hy, hz, lay = [], [], [], []
        for ez in range(self.nz_e):
            for ey in range(self.ny):
                for ex in range(self.nx_e):
                    base = [
                        (ex, ey, ez), (ex + 1, ey, ez), (ex + 1, ey + 1, ez), (ex, ey + 1, ez),
                        (ex, ey, ez + 1), (ex + 1, ey, ez + 1),
                        (ex + 1, ey + 1, ez + 1), (ex, ey + 1, ez + 1),
                    ]
                    conn.append([nid(*b) for b in base])
                    hx.append(xs[ex + 1] - xs[ex])
                    hy.append(ys[ey + 1] - ys[ey])
                    hz.append(self.zs[ez + 1] - self.zs[ez])
                    lay.append(self.z_layer[ez])
        self.conn = np.asarray(conn, dtype=np.int64)         # (ne, 8)
        self.elem_hx = np.asarray(hx, dtype=float)
        self.elem_hy = np.asarray(hy, dtype=float)
        self.elem_hz = np.asarray(hz, dtype=float)
        self.elem_vol = self.elem_hx * self.elem_hy * self.elem_hz
        self.elem_layer = np.asarray(lay, dtype=int)
        # element tensor indices (ez, ey, ex)
        ez, ey, ex = np.meshgrid(np.arange(self.nz_e), np.arange(self.ny),
                                 np.arange(self.nx_e), indexing="ij")
        self.elem_ijk = np.stack([ex.ravel(), ey.ravel(), ez.ravel()], axis=1)

        # per-element material
        E = np.where(self.elem_layer == 1, self.spec.E_skin, self.spec.E_back)
        nu = np.where(self.elem_layer == 1, self.spec.nu_skin, self.spec.nu_back)
        self.elem_mu = E / (2.0 * (1.0 + nu))
        self.elem_lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

        # top-face element selection: topmost skin layer
        self.top_ez = self.nz_e - 1
        self.bot_ez = 0
        self.top_elems = np.flatnonzero(self.elem_ijk[:, 2] == self.top_ez)
        self.bot_elems = np.flatnonzero(self.elem_ijk[:, 2] == self.bot_ez)

        # boundary node sets
        self.bottom_nodes = np.flatnonzero(self.node_ijk[:, 2] == 0)
        self.top_nodes = np.flatnonzero(self.node_ijk[:, 2] == self.nz_e)

        # fixed contact/sensor grid: M = 8 interior points x_i = i/(M+1), on
        # [0,1]^2, mesh-independent.  The mesh has a boundary element layer all
        # round; the contact load is the bilinear hat-basis traction field on
        # this fixed grid (see :meth:`_build_load_basis`).
        self.M_contact = 8
        g = np.arange(1, self.M_contact + 1) / float(self.M_contact + 1)
        Xc, Yc = np.meshgrid(g, g, indexing="xy")
        self.contact_xy = (Xc.ravel(), Yc.ravel())
        self.contact_nodes = None  # filled below (mesh nodes not needed for loads)
        self._build_load_basis()

    def _build_reference(self) -> None:
        # local dof indices (ne, 24); local dof = 3 * corner + component
        self.edof = (3 * self.conn[:, :, None] + np.arange(3)[None, None, :]).reshape(
            self.n_elems, 24)
        self.ndof = 3 * self.n_nodes
        self.fixed_nodes = self.bottom_nodes
        self.free_mask = np.ones(self.ndof, dtype=bool)
        fixed = (3 * self.fixed_nodes[:, None] + np.arange(3)[None, :]).ravel()
        self.free_mask[fixed] = False
        self.free_dofs = np.flatnonzero(self.free_mask)
        self.n_free = self.free_dofs.size
        self.fmap = -np.ones(self.ndof, dtype=np.int64)
        self.fmap[self.free_dofs] = np.arange(self.n_free)

    def _build_gauss_data(self) -> None:
        """Precompute shape derivatives (ne, 8, 3) and weights at the 8 GPs."""
        self.gauss_data: List[Tuple[np.ndarray, np.ndarray]] = []
        inv_hx = 2.0 / self.elem_hx
        inv_hy = 2.0 / self.elem_hy
        inv_hz = 2.0 / self.elem_hz
        for pz in _GP1D:
            for py in _GP1D:
                for px in _GP1D:
                    dN = _gauss_shape(px, py, pz)  # (8, 3) dN/d(xi,eta,zeta)
                    dNdx = np.empty((self.n_elems, 8, 3), dtype=float)
                    dNdx[:, :, 0] = dN[:, 0][None, :] * inv_hx[:, None]
                    dNdx[:, :, 1] = dN[:, 1][None, :] * inv_hy[:, None]
                    dNdx[:, :, 2] = dN[:, 2][None, :] * inv_hz[:, None]
                    w = self.elem_vol / 8.0
                    self.gauss_data.append((dNdx, w))
        # precompute index pattern for sparse stiffness assembly
        R = np.broadcast_to(self.edof[:, :, None], (self.n_elems, 24, 24))
        C = np.broadcast_to(self.edof[:, None, :], (self.n_elems, 24, 24))
        self._R = R
        self._C = C
        self._keep = self.free_mask[R] & self.free_mask[C]
        self._Rf = self.fmap[R[self._keep]]
        self._Cf = self.fmap[C[self._keep]]
        # extrapolation matrices for top / bottom face
        self._n_top_face = self.top_elems.size
        self._n_bot_face = self.bot_elems.size

    def _build_load_basis(self) -> None:
        """``(n_nodes, K)`` consistent nodal forces of the 64 smooth traction patches.

        The surface traction is ``t(x, y) = sum_k (p_k / I_k) phi_k(x, y)``
        with smooth Gaussian patches ``phi_k = exp(-|x-c_k|^2 / (2 ell^2))``
        centred on the fixed ``8 x 8`` contact grid and ``I_k = int phi_k dA``.
        ``p_k`` therefore has units of *total force in patch k* and
        ``F_true = sum_k p_k``.  The consistent nodal force vector on the top
        face is ``f_a = -sum_k p_k (1/I_k) int phi_k N_a dA`` (downward),
        evaluated by 2x2 Gauss quadrature on the top face of the topmost skin
        elements and normalised by the exact column sum so that force balance
        holds to machine precision.
        """
        M = self.M_contact
        K = M * M
        ell = float(self.spec.load_basis_sigma)
        xk = self.contact_xy[0]
        yk = self.contact_xy[1]
        elems = self.top_elems
        local = [4, 5, 6, 7]  # top-face corners in (+-1,+-1)
        nodes = self.conn[elems][:, local]           # (n_face, 4)
        Xf = self.X[nodes]                           # (n_face, 4, 3)
        # Gauss points on the top face: (+-g, +-g), weight 1 each on reference
        g = 1.0 / np.sqrt(3.0)
        gps = [(-g, -g), (g, -g), (g, g), (-g, g)]
        corner_s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        B = np.zeros((self.n_nodes, K), dtype=float)
        for xi, eta in gps:
            N = 0.25 * (1.0 + corner_s[:, 0] * xi) * (1.0 + corner_s[:, 1] * eta)  # (4,)
            # physical coordinates of the GP on each face element
            xgp = np.einsum("c,ec->e", N, Xf[:, :, 0])
            ygp = np.einsum("c,ec->e", N, Xf[:, :, 1])
            wgp = self.elem_hx[elems] * self.elem_hy[elems] / 4.0  # dA weight
            d2 = (xgp[:, None] - xk[None, :]) ** 2 + (ygp[:, None] - yk[None, :]) ** 2
            phi = np.exp(-d2 / (2.0 * ell * ell))
            for c in range(4):
                contrib = (wgp * N[c])[:, None] * phi
                np.add.at(B, nodes[:, c], contrib)
        B /= np.maximum(B.sum(axis=0, keepdims=True), 1e-300)
        self.load_basis = B
        self.load_basis_xi = np.array([xk, yk])

    def contact_force(self, p: np.ndarray) -> np.ndarray:
        """Full external force array ``(n_nodes, 3)`` of contact force vector ``p``."""
        p = np.asarray(p, dtype=float).ravel()
        if p.size != self.M_contact * self.M_contact:
            raise ValueError(f"p must have length {self.M_contact ** 2}")
        f = np.zeros((self.n_nodes, 3), dtype=float)
        f[:, 2] = -(self.load_basis @ p)
        return f

    # ------------------------------------------------------------ kinematics
    def deform_gradient(self, u: np.ndarray):
        """Yield ``(F, dNdx, w)`` per Gauss point, with F (ne, 3, 3)."""
        ne = self.n_elems
        I3 = np.eye(3)[None, :, :]
        for dNdx, w in self.gauss_data:
            ue = u[self.conn]  # (ne, 8, 3)
            F = np.einsum("eai,eaJ->eiJ", ue, dNdx, optimize=True) + I3
            yield F, dNdx, w

    def _internal_force(self, u: np.ndarray, need_tangent: bool = True):
        f_int = np.zeros((self.n_nodes, 3), dtype=float)
        K_coo = None
        if need_tangent:
            K_coo = np.zeros((self.n_elems, 24, 24), dtype=float)
        min_det = np.inf
        mu = self.elem_mu
        lam = self.elem_lam
        for igp, (F, dNdx, w) in enumerate(self.deform_gradient(u)):
            detF = np.linalg.det(F)
            min_det = min(min_det, float(np.min(detF)))
            if not np.all(detF > 1e-12):
                return f_int, None, min_det
            Finv = np.linalg.inv(F)
            G = np.swapaxes(Finv, 1, 2)  # F^{-T}
            lnJ = np.log(detF)
            H = np.einsum("eaJ,eiJ->eai", dNdx, G, optimize=True)
            FdN = np.einsum("eiJ,eaJ->eai", F, dNdx, optimize=True)
            a = (lam * lnJ - mu)[:, None, None]
            r_e = w[:, None, None] * (mu[:, None, None] * FdN + a * H)
            np.add.at(f_int, self.conn, r_e)
            if need_tangent:
                D = np.einsum("eaJ,ebJ->eab", dNdx, dNdx, optimize=True)
                I3 = np.eye(3)
                a2 = mu - lam * lnJ
                a3 = lam
                # K[a,i,b,k] = mu*D[a,b]*delta_ik + a2*H[a,k]*H[b,i] + a3*H[a,i]*H[b,k]
                K1 = mu[:, None, None, None, None] * (
                    D[:, :, None, :, None] * I3[None, None, :, None, :])
                K2 = a2[:, None, None, None, None] * np.einsum(
                    "eak,ebi->eaibk", H, H, optimize=True)
                K3 = a3[:, None, None, None, None] * np.einsum(
                    "eai,ebk->eaibk", H, H, optimize=True)
                K_e = (w[:, None, None, None, None] * (K1 + K2 + K3)).reshape(
                    self.n_elems, 24, 24)
                K_coo += K_e
        return f_int, K_coo, min_det

    def _sparse_stiffness(self, K_e: np.ndarray) -> sp.csr_matrix:
        vals = K_e[self._keep]
        K = sp.coo_matrix((vals, (self._Rf, self._Cf)),
                          shape=(self.n_free, self.n_free)).tocsr()
        K.sum_duplicates()
        return K

    def residual_norm(self, u: np.ndarray, f_ext: np.ndarray) -> Tuple[float, np.ndarray, float]:
        f_int, _, min_det = self._internal_force(u, need_tangent=False)
        R = (f_int - f_ext).reshape(-1)[self.free_dofs]
        return float(np.linalg.norm(R)), f_int, min_det

    def _newton(self, u: np.ndarray, f_ext: np.ndarray, u_bc_bottom: np.ndarray,
                max_iter: Optional[int] = None, tol: Optional[float] = None):
        s = self.spec
        tol = s.newton_tol if tol is None else tol
        max_iter = s.newton_max if max_iter is None else max_iter
        u = u.copy()
        # enforce Dirichlet on the bottom face
        u[self.bottom_nodes] = u_bc_bottom
        f_scale = 1.0 + float(np.linalg.norm(f_ext))
        res = np.inf
        converged = False
        it = 0
        for it in range(1, max_iter + 1):
            f_int, K_e, min_det = self._internal_force(u, need_tangent=True)
            if K_e is None:
                break  # inverted element: do not accept this iterate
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
            # backtracking line search
            alpha = 1.0
            accepted = False
            for _ in range(12):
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
                # accept the smallest step anyway if it is finite; otherwise stop
                if np.isfinite(r_try):
                    u = u_try
                break
        f_int, _, min_det = self._internal_force(u, need_tangent=False)
        return u, f_int, it, res, converged, min_det

    # ------------------------------------------------------------------ solve
    def solve(
        self,
        u_bc_bottom: np.ndarray,
        f_ext: np.ndarray,
        u0: Optional[np.ndarray] = None,
        n_steps: Optional[int] = None,
        ramp_boundary: bool = True,
    ) -> SolidSolution:
        """Solve the 3D equilibrium problem by load stepping + Newton.

        ``u_bc_bottom`` has shape ``(n_bottom, 3)``: prescribed displacement of
        the bottom face nodes.  ``f_ext`` has shape ``(n_nodes, 3)``.
        """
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
            bc_s = u_prev_bc + frac * (u_bc_bottom - u_prev_bc) if ramp_boundary else u_bc_bottom
            f_s = frac * f_ext
            if ramp_from_zero:
                # smooth initial guess for this boundary level: copy the bottom
                # data vertically through the thickness (no inversion)
                grid = np.zeros((self.ny + 1, self.nx + 1, 3), dtype=float)
                grid[self.node_ijk[self.bottom_nodes, 1],
                     self.node_ijk[self.bottom_nodes, 0]] = bc_s
                u = grid[self.node_ijk[:, 1], self.node_ijk[:, 0]].copy()
                u[self.bottom_nodes] = bc_s
            u, f_int, it, res, conv, min_det = self._newton(u, f_s, bc_s)
            tot_it += it
            if not conv:
                break
        # total reaction on the bottom face (internal forces at constrained nodes)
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
        """In-plane Green--Lagrange strain at the 8 GPs of every element: (ne, 8, 3)."""
        out = np.empty((self.n_elems, 8, 3), dtype=float)
        for igp, (F, _, _) in enumerate(self.deform_gradient(u)):
            F11, F12, F13 = F[:, 0, 0], F[:, 0, 1], F[:, 0, 2]
            F21, F22, F23 = F[:, 1, 0], F[:, 1, 1], F[:, 1, 2]
            F31, F32, F33 = F[:, 2, 0], F[:, 2, 1], F[:, 2, 2]
            out[:, igp, 0] = 0.5 * (F11 * F11 + F21 * F21 + F31 * F31 - 1.0)
            out[:, igp, 1] = 0.5 * (F11 * F12 + F21 * F22 + F31 * F32)
            out[:, igp, 2] = 0.5 * (F12 * F12 + F22 * F22 + F32 * F32 - 1.0)
        return out

    def _plane_index(self, plane) -> int:
        if isinstance(plane, (int, np.integer)):
            k = int(plane)
        elif plane == "top":
            k = self.nz_e
        elif plane == "bottom":
            k = 0
        elif plane == "interface":
            # interface plane between backing and the *top* skin layer
            k = self.nz_e - self.spec.nz_skin
        elif plane == "interface_lower":
            k = self.spec.nz_skin
        else:
            raise ValueError(f"unknown observation plane {plane!r}")
        if not (0 <= k <= self.nz_e):
            raise ValueError("plane index out of range")
        return k

    def _project_nodal(self, E_gp: np.ndarray) -> np.ndarray:
        """Project element Gauss-point strains to all nodes, ``(nz+1, ny+1, nx+1, 3)``."""
        vals = np.einsum("rp,epc->erc", _W_ALL, E_gp)  # (ne, 8, 3)
        acc = np.zeros((self.n_nodes, 3), dtype=float)
        cnt = np.zeros(self.n_nodes, dtype=float)
        for c in range(8):
            np.add.at(acc, self.conn[:, c], vals[:, c])
            np.add.at(cnt, self.conn[:, c], 1.0)
        nodal = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
            self.nz_e + 1, self.ny + 1, self.nx + 1, 3)
        return nodal

    def surface_nodal_strain(self, u: np.ndarray, plane="top") -> np.ndarray:
        """In-plane Green--Lagrange strain on a node plane ``k``.

        ``plane`` is an integer node plane (0 = flat bottom, ``nz_e`` = top
        surface) or one of ``'top'``, ``'bottom'``, ``'interface'`` (backing /
        upper skin bonding plane), ``'interface_lower'``.  The Gauss-point
        strains of every element are extrapolated to its 8 corners (2x2x2
        extrapolation) and averaged over the incident elements; the average is
        taken only over skin elements when the plane is an interior plane
        adjacent to the backing (so the interpolation stays inside the soft
        transducer).  Returns ``(ny+1, nx+1, 3)`` ordered ``(E11, E12, E22)``.
        """
        k = self._plane_index(plane)
        E_gp = self._gp_inplane_strain(u)
        # elements incident to plane k
        if k == 0:
            mask = self.elem_ijk[:, 2] == 0
        elif k == self.nz_e:
            mask = self.elem_ijk[:, 2] == self.nz_e - 1
        else:
            mask = (self.elem_ijk[:, 2] == k - 1) | (self.elem_ijk[:, 2] == k)
            # keep only soft skin elements at an interface plane
            if self.elem_layer.size and np.any(mask & (self.elem_layer == 1)):
                mask = mask & (self.elem_layer == 1)
        elems = np.flatnonzero(mask)
        vals = np.einsum("rp,epc->erc", _W_ALL, E_gp[elems])
        acc = np.zeros((self.n_nodes, 3), dtype=float)
        cnt = np.zeros(self.n_nodes, dtype=float)
        nodes = self.conn[elems]
        for c in range(8):
            np.add.at(acc, nodes[:, c], vals[:, c])
            np.add.at(cnt, nodes[:, c], 1.0)
        nodal = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
            self.nz_e + 1, self.ny + 1, self.nx + 1, 3)
        return nodal[k]

    def interp_surface(self, nodal: np.ndarray, xy: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Bilinear interpolation of a face nodal field at points ``xy``.

        ``nodal`` has shape ``(ny+1, nx+1, 3)``; returns ``(M, 3)``.
        """
        X, Y = np.asarray(xy[0], dtype=float), np.asarray(xy[1], dtype=float)
        xs, ys = self.xs, self.ys
        ix = np.clip(np.searchsorted(xs, X) - 1, 0, self.nx_e - 1)
        iy = np.clip(np.searchsorted(ys, Y) - 1, 0, self.ny_e - 1)
        tx = (X - xs[ix]) / (xs[ix + 1] - xs[ix])
        ty = (Y - ys[iy]) / (ys[iy + 1] - ys[iy])
        f00 = nodal[iy, ix]
        f10 = nodal[iy, ix + 1]
        f01 = nodal[iy + 1, ix]
        f11 = nodal[iy + 1, ix + 1]
        tx = tx[:, None]
        ty = ty[:, None]
        return ((1 - tx) * (1 - ty) * f00 + tx * (1 - ty) * f10
                + (1 - tx) * ty * f01 + tx * ty * f11)

    def observe(
        self,
        u: np.ndarray,
        u_ref: Optional[np.ndarray] = None,
        xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        plane="top",
    ) -> np.ndarray:
        """Incremental in-plane strain on the sensor grid, shape ``(M, M, 3)``.

        If ``u_ref`` is given, the pre-bent reference strain is subtracted.
        ``plane`` selects the sensing plane, see :meth:`surface_nodal_strain`.
        """
        if xy is None:
            xy = self.contact_xy
        nodal = self.surface_nodal_strain(u, plane=plane)
        if u_ref is not None:
            nodal = nodal - self.surface_nodal_strain(u_ref, plane=plane)
        vals = self.interp_surface(nodal, xy)
        M = int(round(math.sqrt(vals.shape[0])))
        return vals.reshape(M, M, 3)

    # --------------------------------------------------------- linearisation
    def linearized_strain_response(
        self, u0: np.ndarray, f_ext_columns: np.ndarray,
        xy: Optional[Tuple[np.ndarray, np.ndarray]] = None, plane="top",
    ) -> np.ndarray:
        """Linearised incremental in-plane strain per unit load column.

        ``u0`` is the pre-bent state; ``f_ext_columns`` is ``(n_nodes, 3, K)``
        (or ``(ndof, K)``).  Returns ``(K, M, M, 3)`` linearised strain fields
        ``dE = 0.5 (dF^T F0 + F0^T dF)`` evaluated on the sensor grid.
        """
        if xy is None:
            xy = self.contact_xy
        Fcols = np.asarray(f_ext_columns, dtype=float)
        if Fcols.ndim == 2:
            Fcols = Fcols.reshape(self.n_nodes, 3, -1)
        K = Fcols.shape[2]
        # tangent at u0
        _, K_e, _ = self._internal_force(u0, need_tangent=True)
        Kmat = self._sparse_stiffness(K_e)
        lu = spla.splu(Kmat.tocsc(), permc_spec="MMD_AT_PLUS_A")
        RHS = np.empty((self.n_free, K), dtype=float)
        for k in range(K):
            RHS[:, k] = Fcols[:, :, k].reshape(-1)[self.free_dofs]
        du_free = lu.solve(RHS)  # (n_free, K)
        du_all = np.zeros((self.ndof, K), dtype=float)
        du_all[self.free_dofs] = du_free

        F0_list = [F for (F, _, _) in self.deform_gradient(u0)]
        n_sensor = len(np.asarray(xy[0]).ravel())
        M = int(round(math.sqrt(n_sensor)))
        out = np.empty((K, n_sensor, 3), dtype=float)
        k_plane = self._plane_index(plane)
        # incident element set for the observation plane
        if k_plane == 0:
            emask = self.elem_ijk[:, 2] == 0
        elif k_plane == self.nz_e:
            emask = self.elem_ijk[:, 2] == self.nz_e - 1
        else:
            emask = (self.elem_ijk[:, 2] == k_plane - 1) | (self.elem_ijk[:, 2] == k_plane)
            if np.any(emask & (self.elem_layer == 1)):
                emask = emask & (self.elem_layer == 1)
        elems_obs = np.flatnonzero(emask)
        nodes_obs = self.conn[elems_obs]
        for k in range(K):
            uk = du_all[:, k].reshape(self.n_nodes, 3)
            E_gp = np.empty((self.n_elems, 8, 3), dtype=float)
            for igp, (dNdx, _) in enumerate(self.gauss_data):
                F0 = F0_list[igp]
                dF = np.einsum("eai,eaJ->eiJ", uk[self.conn], dNdx, optimize=True)
                # dE_{IJ} = 0.5 (dF_{mI} F0_{mJ} + F0_{mI} dF_{mJ})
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
            # project the observed plane nodes only
            vals = np.einsum("rp,epc->erc", _W_ALL, E_gp[elems_obs])
            acc = np.zeros((self.n_nodes, 3), dtype=float)
            cnt = np.zeros(self.n_nodes, dtype=float)
            for c in range(8):
                np.add.at(acc, nodes_obs[:, c], vals[:, c])
                np.add.at(cnt, nodes_obs[:, c], 1.0)
            nodal = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
                self.nz_e + 1, self.ny + 1, self.nx + 1, 3)[k_plane]
            out[k] = self.interp_surface(nodal, xy)
        return out.reshape(K, M, M, 3)

    def compliance_kernel(
        self,
        u0: np.ndarray,
        unit_forces: Optional[np.ndarray] = None,
        xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        plane="top",
        rectify: bool = True,
    ) -> np.ndarray:
        """``dq/dp`` at zero contact load on the pre-bent state ``u0``.

        Returns ``(M*M, K)`` where column ``k`` is the peak-principal-strain
        response to a unit downward force on contact node ``k``.
        """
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
            G[:, k] = np.clip(lam, 0.0, None) if rectify else lam
        return G


def bending_displacement_field(
    X: np.ndarray,
    w0: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    z_mid: float,
    eps_x: float = 0.0,
    eps_y: float = 0.0,
) -> np.ndarray:
    """Large-deflection Kirchhoff-type displacement prescribed on the bottom face.

    ``u_z = w0(x, y)``, in-plane ``u_x = -(z - z_mid) w0_x + eps_x (x - 1/2)``,
    ``u_y = -(z - z_mid) w0_y + eps_y (y - 1/2)``.
    """
    u = np.empty_like(X)
    u[:, 0] = -(X[:, 2] - z_mid) * wx + eps_x * (X[:, 0] - 0.5)
    u[:, 1] = -(X[:, 2] - z_mid) * wy + eps_y * (X[:, 1] - 0.5)
    u[:, 2] = w0
    return u
