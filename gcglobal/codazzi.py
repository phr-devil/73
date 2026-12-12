"""Module 2, part 1 -- **component-level** Codazzi difference constraints.

Theory (T-line task 2 / Theorem 3)
---------------------------------
A symmetric ``2 x 2`` tensor field ``Y`` sampled on an ``M x M`` grid is
*Codazzi integrable* when the 1-form built from its **components** is exact,
i.e. when one scalar potential ``q`` satisfies both discrete Codazzi identities

    d_h(i, j) = (Y22[i, j+1] - Y22[i, j]) - (Y12[i+1, j] - Y12[i, j])
    d_v(i, j) = (Y11[i+1, j] - Y11[i, j]) - (Y12[i, j+1] - Y12[i, j])

because ``d_h / h -> dq/dx`` and ``d_v / h -> dq/dy`` with

    dY22/dx = dY12/dy        dY11/dy = dY12/dx .

This is **one single drift per edge, completely independent of the spectral
branches** -- no eigenvalues, no principal-angle transport.  That is the whole
point of the refactor: the earlier "transport the principal frame and compare
amplitudes" formulation gave every branch its own self-consistent drift, which
forced an axis-alignment assumption to break the tie.  A component-level drift
is a statement about ``Y`` alone, so branch disambiguation becomes a property of
the *data* (module 3) instead of an assumption (module 0).

Why the circulation is the right obstruction
-------------------------------------------
``d_e`` is *not* an exact differential of the observation.  Around a plaquette
its circulation is the discrete Codazzi curl

    rho(i, j) = d_h(i, j) + d_v(i, j+1) - d_h(i+1, j) - d_v(i, j) .

For a legal (integrating) field ``rho`` is pure discretisation truncation --
``O(h^2)`` for scheme A, ``O(h^3)`` for scheme B -- hence swallowed by the
outward budget ``w_e`` and Bellman-Ford finds no negative cycle.  A patch that
does *not* integrate (a locally rotated frame, a deviatoric over-stretch)
produces a circulation far above budget, which is exactly the negative cycle
module 2 reports and localises.

Two schemes
-----------
``A``  boundary edges and the default first-order form, needs a ``C^2`` modulus
       ``C2``:      ``d`` uses one forward difference per component,
                   ``w_e = 4 delta_tot + |zeta| C2 h^2``.
``B``  interior edges with the trapezoid weak form (centred transverse
       difference averaged over the two ends of the edge), needs a ``C^3``
       modulus ``C3``:  ``w_e = 3 delta_tot + (1/4) |zeta| C3 h^3``.
       Boundary edges fall back to the scheme-A stencil, which is what makes
       ``B`` a strict drop-in upgrade.

For a Codazzi field the ``O(h^2)`` remainder of scheme B cancels identically
(``d1^2 Y11 = d1 d0 Y12`` follows from ``d1 Y11 = d0 Y12``), which is why ``B``
may legitimately claim a third-order budget; scheme A's remainder does not
cancel, so it must pay ``C2 h^2``.

``zeta = |d_e| / h`` is the local stretch rate.  Because ``d_e`` is a difference
*of* differences, its Taylor remainder does not vanish where the stretch rate
does (a curvature extremum has ``zeta -> 0`` but ``q'' != 0``), so ``zeta`` is
floored at ``zeta_floor`` (0.5 by default).  Flooring only *widens* ``w_e``;
it can never cost soundness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .tensors import TensorField

__all__ = ["EdgeGraph", "build_edge_graph", "truncation_gap", "calibrate", "noniso_edge_budget"]

SCHEMES = ("A", "B")


@dataclass
class EdgeGraph:
    """Grid edges carrying one component-level Codazzi drift and its budget."""

    M: int
    eu: np.ndarray  # (E,) node index of the "low" endpoint
    ev: np.ndarray  # (E,) node index of the "high" endpoint
    drift: np.ndarray  # (E,) d_e along eu -> ev
    w: np.ndarray  # (E,) outward budget, > 0
    eid_h: np.ndarray  # (M, M-1) x-directed edge ids  (i, j) -> (i, j+1)
    eid_v: np.ndarray  # (M-1, M) y-directed edge ids  (i, j) -> (i+1, j)
    scheme: str = "A"
    h: float = 0.0
    delta_tot: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    zeta_floor: float = 0.5
    #: mean of the extra per-edge tolerance (Proposition 2 non-isometry term)
    w_extra: float = 0.0

    @property
    def n_nodes(self) -> int:
        return self.M * self.M

    @property
    def n_edges(self) -> int:
        return int(self.eu.shape[0])

    # ------------------------------------------------------------------ arcs
    def arcs(self) -> List[Tuple[int, int, float, int]]:
        """Difference-constraint arcs ``(tail, head, weight, edge_id)``.

        Each undirected edge becomes two arcs::

            u -> v :  q_v - q_u <=  d_e + w_e
            v -> u :  q_u - q_v <= -d_e + w_e
        """
        out: List[Tuple[int, int, float, int]] = []
        for e in range(self.n_edges):
            de = float(self.drift[e])
            we = float(self.w[e])
            u, v = int(self.eu[e]), int(self.ev[e])
            out.append((u, v, de + we, e))
            out.append((v, u, -de + we, e))
        return out

    # ------------------------------------------------------------ diagnostics
    def holonomy(self) -> np.ndarray:
        """Discrete Codazzi curl around every plaquette, shape ``(M-1, M-1)``."""
        d = self.drift
        h = d[self.eid_h]  # (M, M-1)
        v = d[self.eid_v]  # (M-1, M)
        return h[:-1, :] + v[:, 1:] - h[1:, :] - v[:, :-1]

    def tolerance_report(self) -> Dict[str, float]:
        """Compare the Codazzi curl with the local tolerance budget."""
        rho = self.holonomy()
        w = self.w
        w_plaq = (
            w[self.eid_h][:-1, :]
            + w[self.eid_v][:, 1:]
            + w[self.eid_h][1:, :]
            + w[self.eid_v][:, :-1]
        )
        worst = float(np.max(np.abs(rho))) if rho.size else 0.0
        budget = float(np.min(w_plaq)) if w_plaq.size else 0.0
        margin = float(np.min(w_plaq - np.abs(rho))) if rho.size else float("inf")
        return {
            "max_abs_curl": worst,
            "min_plaquette_budget": budget,
            "min_margin": margin,
            # > 0 means every plaquette is comfortably inside its budget
            "healthy": bool(margin > 0.0),
            "max_w": float(np.max(w)) if w.size else 0.0,
            "mean_w": float(np.mean(w)) if w.size else 0.0,
            "scheme": self.scheme,
        }

    # ------------------------------------------------ negative-cycle localisation
    def violating_plaquettes(self, w: np.ndarray | None = None) -> np.ndarray:
        """Boolean ``(M-1, M-1)`` mask of plaquettes whose curl exceeds budget.

        This is the *local* certificate that a negative cycle exists somewhere
        nearby: a plaquette whose circulation is larger than the sum of its four
        budgets cannot belong to any integrable field.  The abstention policy
        uses it to localise the damage to the offending cells instead of cutting
        whatever cycle Bellman-Ford happened to close (which usually runs from
        the root all the way to the defect).
        """
        rho = self.holonomy()
        ww = self.w if w is None else w
        w_plaq = (
            ww[self.eid_h][:-1, :]
            + ww[self.eid_v][:, 1:]
            + ww[self.eid_h][1:, :]
            + ww[self.eid_v][:, :-1]
        )
        return np.abs(rho) > w_plaq

    def violating_nodes(self, w: np.ndarray | None = None) -> set:
        """Nodes of every plaquette flagged by :meth:`violating_plaquettes`."""
        mask = self.violating_plaquettes(w)
        ii, jj = np.nonzero(mask)
        M = self.M
        out: set = set()
        for i, j in zip(ii.tolist(), jj.tolist()):
            out.update((i * M + j, i * M + j + 1, (i + 1) * M + j, (i + 1) * M + j + 1))
        return out


# --------------------------------------------------------------------- stencils
def _fwd(A: np.ndarray, axis: int) -> np.ndarray:
    """Forward difference along ``axis``; one-sided (backward) at the far end.

    ``out[i] = A[i+1] - A[i]`` and ``out[-1] = A[-1] - A[-2]``, so every grid
    node gets a well-defined increment even on the boundary -- this is the
    "边界用后向差分" rule of the specification.
    """
    out = np.empty_like(A)
    if axis == 1:
        out[:, :-1] = A[:, 1:] - A[:, :-1]
        out[:, -1] = A[:, -1] - A[:, -2]
    elif axis == 0:
        out[:-1, :] = A[1:, :] - A[:-1, :]
        out[-1, :] = A[-1, :] - A[-2, :]
    else:  # pragma: no cover
        raise ValueError("axis must be 0 or 1")
    return out


def _ctr(A: np.ndarray, axis: int) -> np.ndarray:
    """Centred difference along ``axis`` (``A[i+1] - A[i-1]``), one-sided at ends."""
    out = np.empty_like(A)
    if axis == 1:
        out[:, 1:-1] = A[:, 2:] - A[:, :-2]
        out[:, 0] = A[:, 1] - A[:, 0]
        out[:, -1] = A[:, -1] - A[:, -2]
    else:
        out[1:-1, :] = A[2:, :] - A[:-2, :]
        out[0, :] = A[1, :] - A[0, :]
        out[-1, :] = A[-1, :] - A[-2, :]
    return out


def _edge_ids(M: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate the grid edges once; edge ids are stable across schemes."""
    eid_h = np.full((M, M - 1), -1, dtype=int)
    eid_v = np.full((M - 1, M), -1, dtype=int)
    eu: List[int] = []
    ev: List[int] = []
    for i in range(M):
        for j in range(M - 1):
            eid_h[i, j] = len(eu)
            eu.append(i * M + j)
            ev.append(i * M + j + 1)
    for i in range(M - 1):
        for j in range(M):
            eid_v[i, j] = len(eu)
            eu.append(i * M + j)
            ev.append((i + 1) * M + j)
    return eid_h, eid_v, np.asarray(eu, dtype=np.int64), np.asarray(ev, dtype=np.int64)


def _drift_arrays(
    Y11: np.ndarray, Y12: np.ndarray, Y22: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scheme-A and scheme-B drift on the two edge families.

    Returns ``(d_h, d_v, interior_h, interior_v, a_h, a_v)`` where

    * ``d_h``/``d_v`` are the final ``(M, M-1)`` / ``(M-1, M)`` drifts,
    * ``interior_h``/``interior_v`` are boolean masks of the edges where the
      scheme-B stencil is available (the transverse index is interior),
    * ``a_h``/``a_v`` are the scheme-A values (kept for the truncation proxy).
    """
    # ---- scheme A: one forward difference per component (spec, first order)
    a_h = (_fwd(Y22, 1) - _fwd(Y12, 0))[:, : Y22.shape[1] - 1]
    a_v = (_fwd(Y11, 0) - _fwd(Y12, 1))[: Y11.shape[0] - 1, :]

    # ---- scheme B: centred transverse difference averaged over both ends
    M = Y11.shape[0]
    cd_y = _ctr(Y12, 0)  # transverse (row) difference, used by the x-directed edge
    avg_h = 0.25 * (cd_y[:, : M - 1] + cd_y[:, 1:])
    b_h = (_fwd(Y22, 1))[:, : M - 1] - avg_h

    cd_x = _ctr(Y12, 1)  # transverse (column) difference, used by the y-directed edge
    avg_v = 0.25 * (cd_x[: M - 1, :] + cd_x[1:, :])
    b_v = (_fwd(Y11, 0))[: M - 1, :] - avg_v

    interior_h = np.zeros((M, M - 1), dtype=bool)
    interior_h[1 : M - 1, :] = True
    interior_v = np.zeros((M - 1, M), dtype=bool)
    interior_v[:, 1 : M - 1] = True

    return b_h, b_v, interior_h, interior_v, a_h, a_v


def noniso_edge_budget(
    field: TensorField,
    eps_stretch: float,
    kappa_max: float,
    zeta: float,
) -> np.ndarray:
    """``Delta w_e^noniso`` -- extra per-edge tolerance for a non-isometric reference.

    Proposition 2 (T-line) adds an explicit non-isometry budget on top of
    ``delta_tot``:

        delta_noniso = delta_tot + eps + |zeta| sqrt(K_max) (1 + 2 eps) .

    The per-edge remainder is the same statement one scale smaller.  On a
    reference configuration with metric ``g = I + 2 eps`` the component
    derivative ``d_x Y`` picks up a connection term ``Gamma^a_bi Y^b_i``, and a
    per-edge difference multiplies it by ``h``:

        Delta w_e^conn = eps (1 + 2 eps) * ||Y||_e * (h / L) ,
        Delta w_e^curv = eps (1 + 2 eps) * |zeta| sqrt(K_max) * ||b||_e * h ,

    with ``||Y||_e`` the largest component magnitude on the edge and ``L = 1``
    the domain size.  ``zeta`` is the *physical* normal offset of the observed
    surface (``spec.zeta``), not the grid step: using ``h`` here inflates the
    coupling term by two orders of magnitude on a thin shell.

    Two honest caveats:

    * for a **uniform** in-plane prestrain the connection term vanishes
      identically (``dg = 0``), which is the well-known fact that a uniform
      stretch is Codazzi-null -- its circulation is exactly zero, so *no*
      Codazzi budget can catch it.  The non-isometry has to be paid for out of
      ``delta_tot`` itself (that is the ``+ eps`` term), not out of the curl;
    * ``K_max``, ``zeta`` and ``L`` are declared, not measured.  The term is
      modelled, and it is conservative in the only direction that matters: it
      only ever *widens* ``w_e``.
    """
    M = field.M
    h = float(field.h)
    eid_h, eid_v, eu, ev = _edge_ids(M)
    Y = np.stack([np.abs(field.Y11), np.abs(field.Y12), np.abs(field.Y22)], axis=-1)
    ymag = np.max(Y.reshape(M * M, 3), axis=1)

    eps = float(eps_stretch)
    if zeta is None:
        raise ValueError("zeta is the physical offset of the observed surface, not h")
    kap = abs(float(zeta))
    k_sqrt = float(np.sqrt(max(abs(float(kappa_max)), 0.0)))
    coupling = kap * k_sqrt * (1.0 + 2.0 * eps)

    y_e = np.maximum(ymag[eu], ymag[ev])
    delta_w = eps * (1.0 + 2.0 * eps) * y_e * h + coupling * eps
    return np.maximum(delta_w, 0.0)


def build_edge_graph(
    field: TensorField,
    delta_tot: float | None = None,
    scheme: str = "A",
    c2: float = 1.0,
    c3: float = 1.0,
    zeta_floor: float = 0.5,
    w_extra: float | np.ndarray | None = None,
) -> EdgeGraph:
    """Assemble the component-level Codazzi constraint graph.

    ``scheme='A'`` uses the first-order stencil everywhere (needs ``c2``),
    ``'B'`` upgrades the interior edges to the trapezoid stencil and keeps the
    boundary edges at ``A`` (needs ``c3``).

    ``w_extra`` adds a per-edge tolerance on top of the stencil budget -- the
    vehicle for :func:`noniso_edge_budget` (Proposition 2's discrete remainder).
    It can only widen ``w_e``, so it can only weaken the model.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose one of {SCHEMES}")
    M = field.M
    if delta_tot is None:
        delta_tot = field.delta_tot
    h = float(field.h)
    delta = float(delta_tot)

    b_h, b_v, interior_h, interior_v, a_h, a_v = _drift_arrays(
        field.Y11, field.Y12, field.Y22
    )

    if scheme == "A":
        d_h, d_v = a_h, a_v
        upgraded = None
    else:
        d_h = np.where(interior_h, b_h, a_h)
        d_v = np.where(interior_v, b_v, a_v)
        upgraded = (interior_h, interior_v)

    eid_h, eid_v, eu, ev = _edge_ids(M)
    E = eu.size
    drift = np.empty(E, dtype=float)
    drift[eid_h] = d_h
    drift[eid_v] = d_v

    zeta_eff = np.maximum(np.abs(drift) / h, float(zeta_floor))
    # boundary edges keep the first-order stencil, hence the scheme-A budget
    w = 4.0 * delta + zeta_eff * float(c2) * h * h
    if upgraded is not None:
        used_b = np.empty(E, dtype=bool)
        used_b[eid_h] = upgraded[0]
        used_b[eid_v] = upgraded[1]
        w_b = 3.0 * delta + 0.25 * zeta_eff * float(c3) * h**3
        w = np.where(used_b, w_b, w)

    w_extra_total = 0.0
    if w_extra is not None:
        extra = np.asarray(w_extra, dtype=float)
        if extra.ndim == 0:
            w_extra_total = float(extra)
            w = w + w_extra_total
        else:
            if extra.shape != (E,):
                raise ValueError(f"w_extra must be scalar or ({E},), got {extra.shape}")
            if np.any(extra < 0.0):
                raise ValueError("w_extra must be >= 0 (widening only)")
            w = w + extra
            w_extra_total = float(np.mean(extra))

    return EdgeGraph(
        M=M,
        eu=eu,
        ev=ev,
        drift=drift,
        w=w,
        eid_h=eid_h,
        eid_v=eid_v,
        scheme=scheme,
        h=h,
        delta_tot=delta,
        c2=float(c2),
        c3=float(c3),
        zeta_floor=float(zeta_floor),
        w_extra=float(w_extra_total),
    )


# ------------------------------------------------------------------ calibration
def truncation_gap(field: TensorField) -> float:
    """``max_e |d_A(e) - d_B(e)|`` -- a data-driven truncation proxy.

    Scheme B cancels the second-order term of a Codazzi field exactly, so on the
    fields the solver is supposed to accept this gap *is* scheme A's ``O(h^2)``
    remainder (up to the angular factor of the stencil).  It is computed from
    the observation alone -- no ground truth is consulted -- which makes it a
    legitimate prior for the tolerance budgets.
    """
    b_h, b_v, interior_h, interior_v, a_h, a_v = _drift_arrays(
        field.Y11, field.Y12, field.Y22
    )
    gaps = [np.abs(a_h - b_h)[interior_h], np.abs(a_v - b_v)[interior_v]]
    gaps = [g for g in gaps if g.size]
    return float(max((g.max() for g in gaps), default=0.0))


def calibrate(
    field: TensorField, safety: float = 2.5
) -> Dict[str, float]:
    """Turn :func:`truncation_gap` into ``(c2, c3)`` moduli with a safety factor.

    ``c2 = safety * gap / h^2`` reproduces the textbook remainder bound
    ``(h^2 / 2) sup|q''|``; ``c3 = safety * gap / h^3`` is deliberately
    conservative (it charges scheme B the *first-order* remainder of scheme A,
    because the trapezoid stencil trades ``d_y^2 Y12`` for ``d_x d_y Y12`` rather
    than eliminating the ``O(h^2)`` term on a general field).  Even so it leaves
    B's budget well below A's.

    **Calibrate on a clean/nominal frame, never on the frame under test**: a
    non-integrable patch inflates ``gap``, i.e. it would widen its own tolerance
    and absorb itself, and the model could then never be falsified.
    """
    h = float(field.h)
    gap = truncation_gap(field)
    return {
        "gap": gap,
        "c2": safety * gap / (h * h),
        "c3": safety * gap / (h**3),
        "h": h,
    }
