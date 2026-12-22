"""Joint outer-envelope LP for the force certificate (correlation-preserving M4).

The layered pipeline (modules 2-3 plus the downstream box LP) discards
information at exactly one place: the certified amplitude field is reduced to
*independent* per-node intervals ``[q_lb(u), q_ub(u)]``, and the kernel is then
pushed through a box.  Any load ``p`` that maps into the box is accepted, even
when the corresponding ``q = G0 p`` could not be produced by any field that is
simultaneously consistent with the Codazzi difference graph and with the
single-point spectral brackets.  In set terms the layered feasible set is the
box hull of the true feasible set, and hulls can be far larger.

This module keeps the node amplitudes as *variables* of one linear program,
together with the contact load:

    min / max   sum_j p_j
    s.t.        q_v - q_u <=  d_e + w_e        and   q_u - q_v <= -d_e + w_e
                L_u <= q_u <= R_u              (single-point branch brackets)
                A p <= q <= B p ,   p >= 0     (kernel enclosure; A = B = G0 -> q = G0 p)

Three remarks on the formulation:

* the graph constraints act on the same ``q`` that the kernel constraints act
  on, so the LP can only use amplitude fields that are path-consistent;
* the single-point bracket ``[L_u, R_u]`` is the spectral interval of the
  disambiguated branch (module 1's outward bracket, already widened by
  ``delta_tot``); with ``_validate_single_branch`` the caller can ensure that
  the branch has been selected (``SINGLE_COMPONENT``);
* the anchor variant pins one node, ``q(u_ref) = c`` (typically an unloaded
  corner ``c = 0``).  The pin is an *extra assumption*, not a theorem: if the
  true field does not vanish there the feasible set no longer contains the
  truth, so the caller must report coverage honestly.

Bounds come with exact rational dual certificates (``DualCertificate``), the
same weak-duality construction as the layered force LP.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

from .downstream import DualCertificate, _force_upper_bounds, rational_dual_bound

__all__ = ["JointLPResult", "joint_force_lp", "solve_joint_force"]


@dataclass
class JointLPResult:
    status: str
    f_lb: Optional[float] = None
    f_ub: Optional[float] = None
    f_lb_cert: Optional[Fraction] = None
    f_ub_cert: Optional[Fraction] = None
    cert_lb: Optional[DualCertificate] = None
    cert_ub: Optional[DualCertificate] = None
    f_lb_lp: Optional[float] = None
    f_ub_lp: Optional[float] = None
    n_vars: int = 0
    n_nodes: int = 0
    n_loads: int = 0
    n_rows: int = 0
    lp_ms: float = 0.0
    cert_ms: float = 0.0
    message: str = ""


def joint_force_lp(
    drift: np.ndarray,
    w: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    anchor_node: Optional[int] = None,
    anchor_value: float = 0.0,
) -> dict:
    """Assemble the joint LP matrices.

    Variables are ``z = [q_0..q_{n-1}, p_0..p_{K-1}]``.  Returns a dict with
    ``A_ub`` (sparse CSR), ``b_ub``, ``c`` (the *minimisation* objective
    ``sum p`` on the ``p`` block), ``lb``, ``ub`` and ``bounds`` (the
    ``linprog`` bound list).  The graph rows are the two arcs of every edge.
    """
    drift = np.asarray(drift, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    eu = np.asarray(eu, dtype=int).ravel()
    ev = np.asarray(ev, dtype=int).ravel()
    q_lb = np.asarray(q_lb, dtype=float).ravel()
    q_ub = np.asarray(q_ub, dtype=float).ravel()
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    E = eu.size
    n = q_lb.size
    if ev.size != E or drift.size != E or w.size != E:
        raise ValueError("graph arrays must all have length E")
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("A and B must be 2-D with equal shapes")
    if A.shape[0] != n:
        raise ValueError(f"A/B must have one row per node ({n}), got {A.shape[0]}")
    K = A.shape[1]
    if q_ub.size != n:
        raise ValueError("q_lb and q_ub must have one entry per node")

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    b: List[float] = []
    r = 0

    # ---- graph arcs:  q_v - q_u <= d + w ;  q_u - q_v <= -d + w
    for e in range(E):
        u, v = int(eu[e]), int(ev[e])
        d, we = float(drift[e]), float(w[e])
        rows.extend((r, r)); cols.extend((v, u)); vals.extend((1.0, -1.0)); b.append(d + we); r += 1
        rows.extend((r, r)); cols.extend((u, v)); vals.extend((1.0, -1.0)); b.append(-d + we); r += 1

    # ---- envelope:  A p - q <= 0   and   q - B p <= 0
    A_idx = np.nonzero(A)
    for i, j in zip(*A_idx):
        rows.append(r + int(i)); cols.append(n + int(j)); vals.append(float(A[i, j]))
    for i in range(n):
        rows.append(r + i); cols.append(i); vals.append(-1.0)
    b.extend([0.0] * n); r += n

    for i in range(n):
        rows.append(r + i); cols.append(i); vals.append(1.0)
    B_idx = np.nonzero(B)
    for i, j in zip(*B_idx):
        rows.append(r + int(i)); cols.append(n + int(j)); vals.append(-float(B[i, j]))
    b.extend([0.0] * n); r += n

    nv = n + K
    A_ub = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    lb = np.concatenate([q_lb, np.zeros(K)])
    ub = np.concatenate([q_ub, np.full(K, np.inf)])
    if anchor_node is not None:
        u = int(anchor_node)
        if not (0 <= u < n):
            raise ValueError("anchor_node out of range")
        lb[u] = float(anchor_value)
        ub[u] = float(anchor_value)
    bounds = [(float(lb[i]), None if not np.isfinite(ub[i]) else float(ub[i])) for i in range(nv)]
    c = np.concatenate([np.zeros(n), np.ones(K)])
    return {
        "A_ub": A_ub, "b_ub": np.asarray(b, dtype=float), "c": c,
        "lb": lb, "ub": ub, "bounds": bounds, "n": n, "K": K, "E": E, "n_rows": r,
    }


def solve_joint_force(
    drift: np.ndarray,
    w: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    anchor_node: Optional[int] = None,
    anchor_value: float = 0.0,
    certify: bool = True,
) -> JointLPResult:
    """Solve ``min/max sum p`` over the joint feasible set, with dual certificates."""
    lp = joint_force_lp(drift, w, eu, ev, q_lb, q_ub, A, B, anchor_node, anchor_value)
    A_ub, b_ub, c, lb, ub = lp["A_ub"], lp["b_ub"], lp["c"], lp["lb"], lp["ub"]
    bounds, nv, n, K = lp["bounds"], lp["n"] + lp["K"], lp["n"], lp["K"]

    t0 = time.perf_counter()
    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if lo.status == 2:
        return JointLPResult("INFEASIBLE", n_vars=nv, n_nodes=n, n_loads=K,
                             n_rows=lp["n_rows"], lp_ms=(time.perf_counter() - t0) * 1e3,
                             message=str(lo.message))
    if lo.status == 3:
        return JointLPResult("UNBOUNDED", n_vars=nv, n_nodes=n, n_loads=K,
                             n_rows=lp["n_rows"], lp_ms=(time.perf_counter() - t0) * 1e3,
                             message=str(lo.message))
    if lo.status != 0:
        return JointLPResult("NUMERICAL", n_vars=nv, n_nodes=n, n_loads=K,
                             n_rows=lp["n_rows"], lp_ms=(time.perf_counter() - t0) * 1e3,
                             message=str(lo.message))

    hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if hi.status == 3:
        return JointLPResult("UNBOUNDED", n_vars=nv, n_nodes=n, n_loads=K,
                             n_rows=lp["n_rows"], lp_ms=(time.perf_counter() - t0) * 1e3,
                             message=str(hi.message))
    if hi.status != 0:
        return JointLPResult("NUMERICAL", n_vars=nv, n_nodes=n, n_loads=K,
                             n_rows=lp["n_rows"], lp_ms=(time.perf_counter() - t0) * 1e3,
                             message=str(hi.message))
    lp_ms = (time.perf_counter() - t0) * 1e3

    f_lb_lp = max(float(lo.fun), 0.0)
    f_ub_lp = max(float(-hi.fun), 0.0)

    out = JointLPResult(
        "CERTIFIED", f_lb=f_lb_lp, f_ub=f_ub_lp, f_lb_lp=f_lb_lp, f_ub_lp=f_ub_lp,
        n_vars=nv, n_nodes=n, n_loads=K, n_rows=lp["n_rows"], lp_ms=lp_ms,
    )
    if not certify:
        return out

    t1 = time.perf_counter()
    # exact upper bounds: q is boxed by its spectral bracket; p is bounded by
    # the non-negative rows of A (A p <= q <= q_ub)
    ub_p = _force_upper_bounds(A, q_ub)
    ub_list: List[Optional[float]] = [
        float(x) if np.isfinite(x) else None for x in ub[:n]
    ]
    for u in (ub_p if ub_p is not None else [None] * K):
        if u is None:
            ub_list.append(None)
        else:
            uf = float(u)
            if Fraction(uf) < u:            # round outward, never inward
                uf = math.nextafter(uf, math.inf)
            ub_list.append(uf)
    lb_list = [float(x) for x in lb]
    certs = []
    for sense, res in (("min", lo), ("max", hi)):
        y = -res.ineqlin.marginals if res.ineqlin is not None else None
        if y is None:  # pragma: no cover - defensive
            certs.append(DualCertificate(sense=sense, ok=False, message="no duals from HiGHS"))
            continue
        # dense copy of the (sparse) constraint matrix is fine for the sizes used here
        cert = rational_dual_bound(
            A_ub.toarray(), b_ub, c, sense, y,
            lb=lb_list, ub=ub_list, float_bound=(f_lb_lp if sense == "min" else f_ub_lp),
        )
        certs.append(cert)
    out.cert_ms = (time.perf_counter() - t1) * 1e3
    out.cert_lb, out.cert_ub = certs[0], certs[1]
    if certs[0].ok and certs[1].ok:
        out.f_lb_cert = certs[0].bound
        out.f_ub_cert = certs[1].bound
        out.f_lb = float(certs[0].bound_out)
        out.f_ub = float(certs[1].bound_out)
    return out
