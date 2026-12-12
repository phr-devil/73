"""Module 4 -- downstream embodied-task certification.

Given the non-local elastic propagation kernel ``G0 >= 0`` with ``q = G0 p``,
``p >= 0``, the certified amplitude box ``[q_lb, q_ub]`` is pushed through two
linear programs:

* total normal force  ``F = sum_k p_k``  ->  ``[F_LB, F_UB]``;
* contact centroid    ``(x_c, y_c) = (sum p_k x_k, sum p_k y_k) / sum p_k``
  -> certified box, obtained with the **Charnes-Cooper** substitution
  ``y = p / sigma``, ``t = 1 / sigma`` (``sigma = sum p``), which turns the
  linear-fractional program into a standard LP:

      min/max  sum_k x_k y_k
      s.t.     G0 y - t q_ub <= 0 ,  t q_lb - G0 y <= 0 ,
               sum_k y_k = 1 ,  y >= 0 ,  t > 0 .

  The transformation is exact only on the region ``sigma > 0``.  Since
  ``sigma <= F_UB`` for every feasible ``p``, the valid cut ``t >= 1 / F_UB``
  removes the artificial ``t -> 0`` cone without discarding any feasible point.

Overload criterion (three-valued, never guesses):

    J_UB = F_UB - R_safe * F_LB        J_LB = F_LB - R_safe * F_UB

    J_UB <= 0            -> SEPARATED     (worst case still inside the factor)
    J_LB >= 0            -> COLLISION     (certain overload for any admissible p)
    otherwise            -> MUST_ABSTAIN   (the band straddles the threshold)

Kernel-spectrum enclosure (outer-envelope LP)
---------------------------------------------
A single calibrated matrix ``G0`` is a *point* model, not an enclosure.  If the
true forward map ``Phi(p)`` deviates from ``G0 p`` by more than the observation
radius, the box constraint ``q_lb <= G0 p <= q_ub`` can cut the true load out of
its own feasible set -- and then ``F_LB > F_true`` is possible, i.e. the
certificate is confidently wrong (measured: 26.7 % of the samples in
``benchmarks/gauge_ablation.csv``, and 2/42 points in the non-isometric sweep).

The cure used here replaces the point model by a **two-matrix spectral
enclosure** ``0 <= A <= B`` (componentwise) with the *verification condition*

    A p <= Phi(p) <= B p        for every admissible p >= 0 ,

which is one half of the classical monotone-enclosure pair used for interval
linear systems.  Then, for any measurement ``y`` with ``|y - Phi(p)| <= delta``,

    Phi(p) <= B p  and  y - delta <= Phi(p)   =>   B p >= q_lb = y - delta ,
    Phi(p) >= A p  and  Phi(p) <= y + delta   =>   A p <= q_ub = y + delta ,

so the true ``p`` is feasible for

    B p >= q_lb ,   A p <= q_ub ,   p >= 0                       (OE-LP)

and coverage becomes a theorem *given* the enclosure, instead of an empirical
hope pinned on ``delta`` alone.  ``A = B = G0`` reproduces the original box LP
exactly, which is what :func:`certify` still calls.

Two honest caveats, both reported by :func:`validate_envelope`:

* the enclosure itself is only as good as its calibration -- :func:`kernel_envelope`
  turns a *relative* row radius ``rho`` into ``(G - rho|G|, G + rho|G|)``, which
  is a model of the error, not a theorem about it;
* ``A >= 0`` is what keeps the LP bounded (each ``p_j`` is then capped by
  ``min_k q_ub_k / A_kj``).  Clipping a genuinely negative ``A`` entry at zero
  would *break* the enclosure, so the validator refuses to do it silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linprog

__all__ = [
    "ForceBounds",
    "CentroidBounds",
    "DownstreamResult",
    "certify_force",
    "certify_centroid",
    "certify",
    "kernel_envelope",
    "validate_envelope",
    "certify_force_envelope",
    "certify_centroid_envelope",
    "certify_envelope",
]


@dataclass
class ForceBounds:
    status: str
    f_lb: Optional[float] = None
    f_ub: Optional[float] = None
    n_solves: int = 0
    message: str = ""


@dataclass
class CentroidBounds:
    status: str
    x_lo: Optional[float] = None
    x_hi: Optional[float] = None
    y_lo: Optional[float] = None
    y_hi: Optional[float] = None
    n_solves: int = 0
    message: str = ""


@dataclass
class DownstreamResult:
    force: ForceBounds
    centroid: CentroidBounds
    j_ub: float
    j_lb: float
    verdict: str
    r_safe: float

    @property
    def ok(self) -> bool:
        return self.force.status == "CERTIFIED" and self.centroid.status == "CERTIFIED"

    def as_dict(self) -> dict:
        return {
            "force": [self.force.f_lb, self.force.f_ub],
            "centroid_x": [self.centroid.x_lo, self.centroid.x_hi],
            "centroid_y": [self.centroid.y_lo, self.centroid.y_hi],
            "J_UB": self.j_ub,
            "J_LB": self.j_lb,
            "verdict": self.verdict,
            "r_safe": self.r_safe,
        }


def _envelope_rows(A: np.ndarray, B: np.ndarray, q_lb: np.ndarray, q_ub: np.ndarray):
    """Rows of the outer-envelope LP in ``A_ub x <= b_ub`` form.

    ``B p >= q_lb``  ->  ``-B p <= -q_lb``
    ``A p <= q_ub``  ->   `` A p <=  q_ub``
    """
    return np.vstack([-B, A]), np.concatenate([-q_lb, q_ub])


def kernel_envelope(G: np.ndarray, rho) -> tuple:
    """``(A, B) = (G - diag(rho)|G|, G + diag(rho)|G|)`` -- a relative enclosure.

    ``rho`` is the measured *relative* row radius of the kernel error, i.e. the
    enclosure claims

        |Phi_k(p) - (G p)_k| <= rho_k * sum_j |G_kj| p_j      for all p >= 0.

    Three properties are worth stating because the LP depends on them:

    * ``A <= G <= B`` componentwise, and therefore ``A <= B``;
    * the sign pattern of ``G`` is preserved when ``rho_k <= 1``, so
      ``G >= 0 => A >= 0`` -- the rectified kernels used by module 4 keep the
      boundedness precondition;
    * ``rho = 0`` reproduces the point model, i.e. the original box LP.
    """
    G = np.asarray(G, dtype=float)
    if G.ndim != 2:
        raise ValueError("G must be 2-D")
    r = np.asarray(rho, dtype=float)
    if r.ndim == 0:
        r = np.full(G.shape[0], float(r))
    if r.shape != (G.shape[0],):
        raise ValueError(f"rho must be scalar or ({G.shape[0]},), got {r.shape}")
    if not np.all(np.isfinite(r)) or np.any(r < 0.0):
        raise ValueError("rho must be finite and >= 0")
    mag = np.abs(G)
    A = G - r[:, None] * mag
    B = G + r[:, None] * mag
    return A, B


def validate_envelope(A: np.ndarray, B: np.ndarray) -> dict:
    """Structural check of a two-matrix enclosure; never repairs it silently.

    ``ok`` requires ``A <= B`` componentwise (with a relative tolerance) and a
    finite pair.  ``nonneg_A`` reports the boundedness precondition of the
    OE-LP: if some column of ``A`` has no strictly positive entry, that ``p_j``
    is only held down by ``B``, and the LP may legitimately come back
    ``UNBOUNDED``.  Clipping a negative ``A`` entry at zero would *violate*
    ``A p <= Phi(p)``, so it is reported, never applied.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError(f"envelope shape mismatch: A{A.shape} vs B{B.shape}")
    finite = bool(np.all(np.isfinite(A)) and np.all(np.isfinite(B)))
    scale = max(float(np.max(np.abs(A))), float(np.max(np.abs(B))), 1e-300)
    slack = float(np.min(B - A))
    return {
        "ok": bool(finite and slack >= -1e-12 * scale),
        "finite": finite,
        "min_slack": slack,
        "min_A": float(np.min(A)),
        "max_A": float(np.max(A)),
        "max_B": float(np.max(B)),
        "n_negative_A": int(np.sum(A < 0.0)),
        "nonneg_A": bool(np.all(A >= 0.0)),
        "n_free_columns": int(np.sum(~np.any(A > 0.0, axis=0))),
        "n_free_columns_B": int(np.sum(~np.any(B > 0.0, axis=0))),
    }


def certify_force_envelope(
    A: np.ndarray, B: np.ndarray, q_lb: np.ndarray, q_ub: np.ndarray
) -> ForceBounds:
    """``[min, max] sum p`` s.t. ``B p >= q_lb``, ``A p <= q_ub``, ``p >= 0``."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"A and B must match, got {A.shape} vs {B.shape}")
    info = validate_envelope(A, B)
    if not info["ok"]:
        return ForceBounds("INVALID_ENVELOPE", message="A <= B (componentwise) is violated")

    q_lb = np.asarray(q_lb, dtype=float).ravel()
    q_ub = np.asarray(q_ub, dtype=float).ravel()
    if q_lb.shape != (A.shape[0],) or q_ub.shape != (A.shape[0],):
        raise ValueError("q_lb/q_ub must match the row count of A/B")
    if not (np.all(np.isfinite(q_lb)) and np.all(np.isfinite(q_ub))):
        return ForceBounds("INVALID_ENVELOPE", message="q_lb/q_ub must be finite")

    K = A.shape[1]
    A_ub, b_ub = _envelope_rows(A, B, q_lb, q_ub)
    c = np.ones(K)
    n = 0

    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    n += 1
    if lo.status == 2:
        return ForceBounds("INFEASIBLE", n_solves=n, message=lo.message)
    if lo.status == 3:
        return ForceBounds("UNBOUNDED", n_solves=n, message=lo.message)
    if lo.status != 0:
        return ForceBounds("NUMERICAL", n_solves=n, message=lo.message)

    hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    n += 1
    if hi.status == 3:
        return ForceBounds("UNBOUNDED", n_solves=n, message=hi.message)
    if hi.status != 0:
        return ForceBounds("NUMERICAL", n_solves=n, message=hi.message)

    f_lb = max(float(lo.fun), 0.0)  # lo minimises sum p
    f_ub = max(float(-hi.fun), 0.0)  # hi minimises -sum p  ->  maximises sum p
    msg = "" if info["nonneg_A"] else (
        f"A has {info['n_negative_A']} negative entries; boundedness rests on B"
    )
    return ForceBounds("CERTIFIED", f_lb=f_lb, f_ub=f_ub, n_solves=n, message=msg)


def certify_force(G: np.ndarray, q_lb: np.ndarray, q_ub: np.ndarray) -> ForceBounds:
    """``[min, max] sum p`` s.t. ``q_lb <= G p <= q_ub``, ``p >= 0`` (HiGHS).

    Degenerate case ``A = B = G`` of the outer-envelope LP.
    """
    return certify_force_envelope(G, G, q_lb, q_ub)


def certify_centroid_envelope(
    A: np.ndarray,
    B: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    f_ub: float,
) -> CentroidBounds:
    """Charnes-Cooper LP for the centroid box of the outer-envelope set."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"A and B must match, got {A.shape} vs {B.shape}")
    K = A.shape[1]
    if f_ub <= 0.0:
        return CentroidBounds("DEGENERATE", message="no admissible pressure (F_UB = 0)")
    q_lb = np.asarray(q_lb, dtype=float).ravel()
    q_ub = np.asarray(q_ub, dtype=float).ravel()

    # -B y + q_lb t <= 0  and  A y - q_ub t <= 0
    A_ub = np.vstack(
        [
            np.hstack([-B, q_lb.reshape(-1, 1)]),
            np.hstack([A, -q_ub.reshape(-1, 1)]),
        ]
    )
    b_ub = np.zeros(A_ub.shape[0])
    A_eq = np.zeros((1, K + 1))
    A_eq[0, :K] = 1.0
    b_eq = np.array([1.0])

    t_lo = 1.0 / f_ub
    bounds = [(0.0, None)] * K + [(t_lo, None)]

    n = 0
    out = {}
    for name, vec in (("x", xs), ("y", ys)):
        obj = np.concatenate([vec, np.zeros(1)])
        r_lo = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        n += 1
        if r_lo.status != 0:
            return CentroidBounds("UNBOUNDED" if r_lo.status == 3 else "NUMERICAL", n_solves=n, message=r_lo.message)
        r_hi = linprog(-obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        n += 1
        if r_hi.status != 0:
            return CentroidBounds("UNBOUNDED" if r_hi.status == 3 else "NUMERICAL", n_solves=n, message=r_hi.message)
        out[name] = (float(r_lo.fun), float(-r_hi.fun))

    return CentroidBounds(
        "CERTIFIED",
        x_lo=out["x"][0],
        x_hi=out["x"][1],
        y_lo=out["y"][0],
        y_hi=out["y"][1],
        n_solves=n,
    )


def certify_centroid(
    G: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    f_ub: float,
) -> CentroidBounds:
    """Charnes-Cooper LP for the certified contact centroid box (box model)."""
    return certify_centroid_envelope(G, G, q_lb, q_ub, xs, ys, f_ub)


def certify_envelope(
    A: np.ndarray,
    B: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    r_safe: float = 1.25,
) -> DownstreamResult:
    """Downstream certification on a two-matrix kernel enclosure."""
    force = certify_force_envelope(A, B, q_lb, q_ub)
    if force.status != "CERTIFIED":
        return DownstreamResult(
            force=force,
            centroid=CentroidBounds("SKIPPED", message="force bounds unavailable"),
            j_ub=float("inf"),
            j_lb=float("-inf"),
            verdict="MUST_ABSTAIN",
            r_safe=r_safe,
        )

    assert force.f_lb is not None and force.f_ub is not None
    centroid = certify_centroid_envelope(A, B, q_lb, q_ub, xs, ys, force.f_ub)

    j_ub = force.f_ub - r_safe * force.f_lb
    j_lb = force.f_lb - r_safe * force.f_ub
    if centroid.status != "CERTIFIED":
        verdict = "MUST_ABSTAIN"
    elif j_ub <= 0.0:
        verdict = "SEPARATED"
    elif j_lb >= 0.0:
        verdict = "COLLISION"
    else:
        verdict = "MUST_ABSTAIN"

    return DownstreamResult(
        force=force,
        centroid=centroid,
        j_ub=float(j_ub),
        j_lb=float(j_lb),
        verdict=verdict,
        r_safe=r_safe,
    )


def certify(
    G: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    r_safe: float = 1.25,
) -> DownstreamResult:
    """Full downstream certification: force box, centroid box, overload verdict.

    Point-model special case (``A = B = G``) of :func:`certify_envelope`.
    """
    return certify_envelope(G, G, q_lb, q_ub, xs, ys, r_safe)
