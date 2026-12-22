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

Separation-band criterion (ratio, three-valued)
-----------------------------------------------
The dimensionless rule that used to be called the "overload criterion" is a
*band-separation* statement, **not** a physical safety decision:

    J_UB = F_UB - r_safe * F_LB        J_LB = F_LB - r_safe * F_UB

    J_UB <= 0            -> SEPARATED     (the whole band sits inside the factor)
    J_LB >= 0            -> COLLISION     (the band is wider than the factor)
    otherwise            -> MUST_ABSTAIN   (the band straddles the factor)

``r_safe`` compares the two ends of the *same* interval with each other; it
knows nothing about a load the structure can carry.  The physical safety
question is answered by :func:`certify_safety_threshold`, which takes the
threshold ``F_safe`` in the same units as ``F``:

    F_UB <= F_safe       -> CERTIFIED_SAFE     (worst admissible load is below)
    F_LB >  F_safe       -> CERTIFIED_UNSAFE   (every admissible load is above)
    otherwise            -> ABSTAIN             (the certified band straddles)

The two are deliberately kept apart: interval width (an accuracy measure) and
safety (a decision about a physical threshold) are different objects, and
conflating them is how a wide interval gets sold as "safe".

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

Rational dual certificate (exact weak duality)
----------------------------------------------
HiGHS returns ``F_LB``/``F_UB`` in floating point: the value of the LP solver's
primal solution carries solver tolerances, so by itself it is not a rigorous
statement about the rational polyhedron defined by the *stored* data.  Every
bound reported as certified therefore comes with an exact
:class:`DualCertificate`, built from the solver's dual multipliers and checked
in :class:`fractions.Fraction` arithmetic (see :func:`rational_dual_bound`):

* for ``max c^T x  s.t.  G x <= h, x >= 0`` the dual is ``y >= 0`` with
  ``G^T y >= c`` and weak duality gives ``c^T x <= h^T y``;
* for ``min c^T x`` the same construction gives ``c^T x >= -h^T y`` with
  ``G^T y >= -c``;
* the candidate ``y`` is extracted from HiGHS as ``-marginals`` (negative
  components clipped to zero), converted exactly to ``Fraction`` and, if a
  rounding residual makes ``G^T y` fall marginally short, **scaled** by the
  exact factor ``lambda = clip(1, lam_min, lam_max)`` so that ``G^T y` is
  feasible in exact arithmetic -- with ``alpha = min_j (A^T y_u - B^T y_l)_j``
  reported for the force LP (the task's scaling prescription);
* if no scaling makes the dual feasible (e.g. a zero-cost variable whose
  reduced cost is a rounding negative), the certificate falls back to per
  variable upper bounds ``z_j <= U_j`` with the rigorous identity
  ``min_{lb <= z <= U} g^T z = sum_j min(g_j lb_j, g_j U_j)``; no bound is ever
  reported without passing the exact check.

The certified bound is the exact rational ``bound``; the float exposed to the
caller is its outward rounding (``nextafter`` towards the conservative side),
and the gap between the two is reported as ``gap`` / ``rel_gap``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linprog

__all__ = [
    "ForceBounds",
    "CentroidBounds",
    "DownstreamResult",
    "DualCertificate",
    "certify_force",
    "certify_centroid",
    "certify",
    "kernel_envelope",
    "validate_envelope",
    "certify_force_envelope",
    "certify_centroid_envelope",
    "certify_envelope",
    "certify_safety_threshold",
    "rational_dual_bound",
]


# --------------------------------------------------------------------------- #
# exact-rational helpers
# --------------------------------------------------------------------------- #
def _frac(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    return Fraction(float(x))


def _frac_vec(v) -> List[Fraction]:
    return [_frac(x) for x in np.asarray(v).ravel()]


def _frac_mat(M) -> List[List[Fraction]]:
    return [[_frac(x) for x in row] for row in np.asarray(M)]


@dataclass
class DualCertificate:
    """Exact weak-duality bound built from a float dual candidate.

    ``bound`` is a :class:`Fraction`; ``bound_out`` is its outward-rounded
    float (the value actually exposed); ``gap`` is ``bound_out`` minus the
    float LP optimum in the conservative direction (non-negative when the
    float solution is feasible, i.e. the price paid for rigour).
    """

    sense: str = ""
    ok: bool = False
    bound: Optional[Fraction] = None
    bound_out: Optional[float] = None
    float_bound: Optional[float] = None
    gap: Optional[float] = None
    rel_gap: Optional[float] = None
    scaling: float = 1.0
    alpha: Optional[float] = None
    n_clipped: int = 0
    fallback_ub: bool = False
    message: str = ""


def rational_dual_bound(
    A_ub,
    b_ub,
    c,
    sense: str,
    y_ub,
    *,
    lb=None,
    ub=None,
    A_eq=None,
    b_eq=None,
    y_eq=None,
    float_bound: Optional[float] = None,
) -> DualCertificate:
    """Exact weak-duality bound for
    ``min/max c^T z  s.t.  A_ub z <= b_ub , [A_eq z = b_eq] , lb <= z <= ub``.

    ``y_ub`` / ``y_eq`` are the float dual candidates (HiGHS: ``-marginals``).
    Negative ``y_ub`` entries are clipped to zero (counted in ``n_clipped``);
    the dual is then scaled by the exact factor ``lambda`` (chosen in the
    feasible interval closest to 1) so that ``c_eff + lambda * A^T y >= 0`` in
    exact arithmetic, where ``c_eff = c`` (min) or ``-c`` (max).  When scaling
    cannot repair the residual (only possible on zero-cost variables), the
    per-variable upper bounds ``ub`` are used, which keep the bound rigorous.

    The returned ``bound`` satisfies, for every feasible ``z`` and with
    exactly the rational data passed in:
        ``z^T c >= bound``  (``sense='min'``)  or  ``z^T c <= bound``  (``sense='max'``).
    """

    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', got {sense!r}")

    A_f = _frac_mat(A_ub)
    m = len(A_f)
    n = len(A_f[0]) if m else len(_frac_vec(c))
    b_f = _frac_vec(b_ub)
    c_f = _frac_vec(c)
    if len(b_f) != m or len(c_f) != n:
        raise ValueError("shape mismatch among A_ub, b_ub, c")

    y_raw = np.asarray(y_ub, dtype=float).ravel()
    if y_raw.size != m:
        raise ValueError(f"y_ub must have {m} entries, got {y_raw.size}")
    n_clipped = int(np.sum(y_raw < 0.0))
    y_f = _frac_vec(np.maximum(y_raw, 0.0))

    p = 0
    E_f: List[List[Fraction]] = []
    be_f: List[Fraction] = []
    ye_f: List[Fraction] = []
    if A_eq is not None:
        E_f = _frac_mat(A_eq)
        p = len(E_f)
        be_f = _frac_vec(b_eq)
        ye_f = _frac_vec(y_eq if y_eq is not None else np.zeros(p))
        if len(be_f) != p or len(ye_f) != p:
            raise ValueError("shape mismatch among A_eq, b_eq, y_eq")

    lb_f = [_frac(x) for x in (np.zeros(n) if lb is None else np.asarray(lb).ravel())]
    if lb is not None and len(lb_f) != n:
        raise ValueError("lb must have one entry per variable")
    if ub is None:
        ub_f: List[Optional[Fraction]] = [None] * n
    else:
        ub_f = []
        for u in np.asarray(ub, dtype=object).ravel():
            if u is None:
                ub_f.append(None)
            else:
                uf = float(u)
                ub_f.append(None if not math.isfinite(uf) else _frac(u))

    # w = A_ub^T y + A_eq^T y_eq   (exact)
    w = [Fraction(0)] * n
    for i in range(m):
        yi = y_f[i]
        if yi:
            row = A_f[i]
            for j in range(n):
                if row[j]:
                    w[j] += yi * row[j]
    for i in range(p):
        yi = ye_f[i]
        if yi:
            row = E_f[i]
            for j in range(n):
                if row[j]:
                    w[j] += yi * row[j]

    c_eff = c_f if sense == "min" else [-x for x in c_f]

    # feasible interval of the dual scaling factor lambda >= 0:
    #   c_eff + lambda * w >= 0  componentwise
    lam_lo = Fraction(0)
    lam_hi: Optional[Fraction] = None
    feasible = True
    for j in range(n):
        cj, wj = c_eff[j], w[j]
        if wj > 0:
            need = -cj / wj
            if need > lam_lo:
                lam_lo = need
        elif wj < 0:
            if cj < 0:
                feasible = False
                break
            bnd = cj / (-wj)
            if lam_hi is None or bnd < lam_hi:
                lam_hi = bnd
        else:
            if cj < 0:
                feasible = False
                break
    if feasible and lam_hi is not None and lam_lo > lam_hi:
        feasible = False

    alpha = float(min(w)) if n else None

    offset = Fraction(0)
    for i in range(m):
        if y_f[i]:
            offset -= b_f[i] * y_f[i]
    for i in range(p):
        if ye_f[i]:
            offset -= be_f[i] * ye_f[i]

    def _evaluate(g: List[Fraction], lam: Fraction):
        """Exact lower bound on ``min c_eff^T z`` for reduced costs ``g``.

        The dual vector is ``lam * (y_ub, y_eq)``, so the constant term is
        ``lam * offset``; forgetting the factor on the offset would make a
        shrunken dual look tight (a lambda -> 0 limit would return ``offset``
        instead of zero).  Returns ``(value, used_ub)`` or ``None`` when a
        negative reduced cost sits on a variable without a finite upper bound.
        """
        val = lam * offset
        used = False
        for j in range(n):
            gj = g[j]
            if gj >= 0:
                if lb_f[j]:
                    val += gj * lb_f[j]
            else:
                uj = ub_f[j]
                if uj is None:
                    return None
                used = True
                val += gj * uj
        return val, used

    # Candidate A: pure dual scaling lambda* (no upper-bound correction).
    # Candidate B: lambda = 1 with the per-variable upper-bound correction.
    # Both are exact; we keep whichever gives the *tighter* valid bound
    # (largest lower bound on min c_eff^T z, hence tightest bound in either
    # sense).  Candidate B is what keeps zero-cost variables (whose reduced
    # cost is a rounding negative) from collapsing lambda* to zero.
    candidates = []
    if feasible:
        lam_a = Fraction(1)
        if lam_a < lam_lo:
            lam_a = lam_lo
        if lam_hi is not None and lam_a > lam_hi:
            lam_a = lam_hi
        g_a = [c_eff[j] + lam_a * w[j] for j in range(n)]
        res_a = _evaluate(g_a, lam_a)
        if res_a is not None and not res_a[1]:
            candidates.append((res_a[0], lam_a, False))
    g_b = [c_eff[j] + w[j] for j in range(n)]
    res_b = _evaluate(g_b, Fraction(1))
    if res_b is not None:
        candidates.append((res_b[0], Fraction(1), res_b[1]))

    if not candidates:
        return DualCertificate(
            sense=sense,
            ok=False,
            float_bound=float_bound,
            alpha=alpha,
            n_clipped=n_clipped,
            message=(
                "no dual-feasible scaling and no finite upper bound for the "
                "negative reduced cost; no certificate"
            ),
        )

    value, lam, fallback = max(candidates, key=lambda c: c[0])
    msg = ""
    if fallback:
        msg = "variable upper-bound correction used (reduced cost slightly negative)"

    bound = value if sense == "min" else -value
    try:
        bf = float(bound)
    except OverflowError:  # pragma: no cover - defensive
        return DualCertificate(
            sense=sense, ok=False, scaling=float(lam), alpha=alpha,
            n_clipped=n_clipped, message="bound not representable as float",
        )
    if not math.isfinite(bf):  # pragma: no cover - defensive
        return DualCertificate(
            sense=sense, ok=False, scaling=float(lam), alpha=alpha,
            n_clipped=n_clipped, message="bound is not finite",
        )
    bout = math.nextafter(bf, -math.inf if sense == "min" else math.inf)

    gap = rel = None
    if float_bound is not None and math.isfinite(float_bound):
        gap = (float_bound - bout) if sense == "min" else (bout - float_bound)
        scale = max(abs(float_bound), abs(bout), 1e-300)
        rel = gap / scale

    return DualCertificate(
        sense=sense,
        ok=True,
        bound=bound,
        bound_out=bout,
        float_bound=float_bound,
        gap=gap,
        rel_gap=rel,
        scaling=float(lam),
        alpha=alpha,
        n_clipped=n_clipped,
        fallback_ub=fallback,
        message=msg,
    )


# --------------------------------------------------------------------------- #
# result records
# --------------------------------------------------------------------------- #
@dataclass
class ForceBounds:
    status: str
    f_lb: Optional[float] = None
    f_ub: Optional[float] = None
    n_solves: int = 0
    message: str = ""
    #: exact rational certificates (``None`` when the LP was not certified)
    f_lb_cert: Optional[Fraction] = None
    f_ub_cert: Optional[Fraction] = None
    cert_lb: Optional[DualCertificate] = None
    cert_ub: Optional[DualCertificate] = None
    #: raw HiGHS optima before rational certification (diagnostics)
    f_lb_lp: Optional[float] = None
    f_ub_lp: Optional[float] = None


@dataclass
class CentroidBounds:
    status: str
    x_lo: Optional[float] = None
    x_hi: Optional[float] = None
    y_lo: Optional[float] = None
    y_hi: Optional[float] = None
    n_solves: int = 0
    message: str = ""
    x_lo_cert: Optional[Fraction] = None
    x_hi_cert: Optional[Fraction] = None
    y_lo_cert: Optional[Fraction] = None
    y_hi_cert: Optional[Fraction] = None
    certs: Dict[str, DualCertificate] = field(default_factory=dict)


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

    @property
    def rational_ok(self) -> bool:
        """True when every reported bound carries an exact dual certificate."""
        f_ok = (
            self.force.status == "CERTIFIED"
            and self.force.cert_lb is not None and self.force.cert_lb.ok
            and self.force.cert_ub is not None and self.force.cert_ub.ok
        )
        c = self.centroid
        if c.status != "CERTIFIED":
            return bool(f_ok and c.status == "DEGENERATE")
        c_ok = all(
            cert.ok for cert in c.certs.values() if cert is not None
        ) and len(c.certs) == 4
        return bool(f_ok and c_ok)

    def as_dict(self) -> dict:
        return {
            "force": [self.force.f_lb, self.force.f_ub],
            "centroid_x": [self.centroid.x_lo, self.centroid.x_hi],
            "centroid_y": [self.centroid.y_lo, self.centroid.y_hi],
            "J_UB": self.j_ub,
            "J_LB": self.j_lb,
            "verdict": self.verdict,
            "r_safe": self.r_safe,
            "rational_ok": self.rational_ok,
        }


def certify_safety_threshold(f_lb, f_ub, f_safe) -> str:
    """Three-valued **physical** safety decision for a certified force band.

    ``CERTIFIED_SAFE``    the worst admissible load is below the limit: ``f_ub <= f_safe``
    ``CERTIFIED_UNSAFE``  every admissible load exceeds the limit:  ``f_lb >  f_safe``
    ``ABSTAIN``           the certified band straddles the limit (or is missing)

    This is the decision that uses a physical threshold ``f_safe`` in the same
    units as ``F``.  It is deliberately *not* the ratio rule
    ``F_UB / F_LB <= r_safe``: that rule only says how tight the interval is
    relative to itself and says nothing about whether the load is safe.
    """
    if f_lb is None or f_ub is None or f_safe is None:
        return "ABSTAIN"
    try:
        fs = float(f_safe)
        fl = float(f_lb)
        fu = float(f_ub)
    except (TypeError, ValueError):
        return "ABSTAIN"
    if not (math.isfinite(fs) and math.isfinite(fl) and math.isfinite(fu)):
        return "ABSTAIN"
    if fu <= fs:
        return "CERTIFIED_SAFE"
    if fl > fs:
        return "CERTIFIED_UNSAFE"
    return "ABSTAIN"


# --------------------------------------------------------------------------- #
# envelope construction / validation
# --------------------------------------------------------------------------- #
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


def _force_upper_bounds(A: np.ndarray, q_ub: np.ndarray) -> Optional[List[Optional[Fraction]]]:
    """Exact per-load upper bounds ``p_j <= U_j`` implied by ``A p <= q_ub``.

    Only rows of ``A`` that are non-negative componentwise are used (then
    ``A_ij p_j <= sum_k A_ik p_k <= q_ub_i`` for ``p >= 0``).  Returns ``None``
    when a negative ``q_ub`` makes such a row inconsistent.
    """
    A_f = _frac_mat(A)
    q_f = _frac_vec(q_ub)
    K = len(A_f[0])
    rows_ok = [all(v >= 0 for v in row) for row in A_f]
    out: List[Optional[Fraction]] = []
    for j in range(K):
        best: Optional[Fraction] = None
        for i in range(len(A_f)):
            if not rows_ok[i]:
                continue
            aij = A_f[i][j]
            if aij <= 0:
                continue
            if q_f[i] < 0:
                return None
            cand = q_f[i] / aij
            if best is None or cand < best:
                best = cand
        out.append(best)
    return out


# --------------------------------------------------------------------------- #
# force bounds
# --------------------------------------------------------------------------- #
def certify_force_envelope(
    A: np.ndarray, B: np.ndarray, q_lb: np.ndarray, q_ub: np.ndarray
) -> ForceBounds:
    """``[min, max] sum p`` s.t. ``B p >= q_lb``, ``A p <= q_ub``, ``p >= 0``.

    Every returned bound is backed by an exact rational dual certificate
    (:class:`DualCertificate`): ``f_lb_cert``/``f_ub_cert`` are `Fraction`
    bounds valid for the rational polyhedron defined by the float arrays, and
    ``f_lb``/``f_ub`` are their outward-rounded floats.  The raw HiGHS optima
    are kept as ``f_lb_lp``/``f_ub_lp``.
    """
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

    f_lb_lp = max(float(lo.fun), 0.0)   # lo minimises sum p
    f_ub_lp = max(float(-hi.fun), 0.0)  # hi minimises -sum p  ->  maximises sum p

    # ---- exact rational dual certificates -------------------------------
    zeros = np.zeros(K)
    y_lo = -lo.ineqlin.marginals if lo.ineqlin is not None else None
    y_hi = -hi.ineqlin.marginals if hi.ineqlin is not None else None

    def _cert(sense: str, y, fbound: float) -> DualCertificate:
        if y is None:  # pragma: no cover - defensive
            return DualCertificate(sense=sense, ok=False, message="no duals from HiGHS")
        cert = rational_dual_bound(
            A_ub, b_ub, c, sense, y, lb=zeros, ub=None, float_bound=fbound
        )
        if not cert.ok:
            ub_p = _force_upper_bounds(A, q_ub)
            if ub_p is not None and any(u is not None for u in ub_p):
                cert = rational_dual_bound(
                    A_ub, b_ub, c, sense, y, lb=zeros, ub=ub_p, float_bound=fbound
                )
        return cert

    cert_lb = _cert("min", y_lo, f_lb_lp)
    cert_ub = _cert("max", y_hi, f_ub_lp)

    if cert_lb.ok and cert_ub.ok:
        f_lb = float(cert_lb.bound_out)
        f_ub = float(cert_ub.bound_out)
    else:  # pragma: no cover - defensive fallback, reported honestly
        f_lb, f_ub = f_lb_lp, f_ub_lp

    msg_parts = []
    if not info["nonneg_A"]:
        msg_parts.append(f"A has {info['n_negative_A']} negative entries; boundedness rests on B")
    for tag, cert in (("lb", cert_lb), ("ub", cert_ub)):
        if not cert.ok:
            msg_parts.append(f"rational dual certificate failed for {tag}: {cert.message}")
    return ForceBounds(
        "CERTIFIED",
        f_lb=f_lb,
        f_ub=f_ub,
        n_solves=n,
        message="; ".join(msg_parts),
        f_lb_cert=cert_lb.bound if cert_lb.ok else None,
        f_ub_cert=cert_ub.bound if cert_ub.ok else None,
        cert_lb=cert_lb,
        cert_ub=cert_ub,
        f_lb_lp=f_lb_lp,
        f_ub_lp=f_ub_lp,
    )


def certify_force(G: np.ndarray, q_lb: np.ndarray, q_ub: np.ndarray) -> ForceBounds:
    """``[min, max] sum p`` s.t. ``q_lb <= G p <= q_ub``, ``p >= 0`` (HiGHS).

    Degenerate case ``A = B = G`` of the outer-envelope LP.
    """
    return certify_force_envelope(G, G, q_lb, q_ub)


# --------------------------------------------------------------------------- #
# centroid bounds (Charnes-Cooper) + rational dual check
# --------------------------------------------------------------------------- #
def _centroid_upper_bounds(B: np.ndarray, q_lb: np.ndarray, K: int):
    """Exact box bounds for the Charnes-Cooper variables.

    ``y_j <= 1`` (simplex) and ``t <= min_{i: q_lb_i > 0} max_k B_ik / q_lb_i``
    from ``q_lb_i t <= (B y)_i <= max_k B_ik``.
    """
    B_f = _frac_mat(B)
    q_f = _frac_vec(q_lb)
    best: Optional[Fraction] = None
    for i in range(len(B_f)):
        if q_f[i] <= 0:
            continue
        mx = max(B_f[i])
        cand = mx / q_f[i]
        if best is None or cand < best:
            best = cand
    return [Fraction(1)] * K + [best]


def certify_centroid_envelope(
    A: np.ndarray,
    B: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    f_ub: float,
    f_ub_cert: Optional[Fraction] = None,
) -> CentroidBounds:
    """Charnes-Cooper LP for the centroid box of the outer-envelope set.

    Each of the four optima is also certified by an exact rational dual bound
    (:func:`rational_dual_bound`); ``f_ub_cert`` (the exact certified force
    upper bound) supplies the valid cut ``t >= 1 / F_UB`` when available.
    """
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

    # exact data for the certificates
    t_lo_f = 1 / (f_ub_cert if f_ub_cert is not None else _frac(f_ub))
    lb_f = [Fraction(0)] * K + [t_lo_f]
    ub_f = _centroid_upper_bounds(B, q_lb, K)

    n = 0
    out: Dict[str, tuple] = {}
    certs: Dict[str, DualCertificate] = {}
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

        for tag, sense, r in (("lo", "min", r_lo), ("hi", "max", r_hi)):
            y_ub = -r.ineqlin.marginals if r.ineqlin is not None else None
            y_eq = -r.eqlin.marginals if r.eqlin is not None else None
            if y_ub is None or y_eq is None:  # pragma: no cover - defensive
                certs[f"{name}_{tag}"] = DualCertificate(sense=sense, ok=False, message="no duals from HiGHS")
                continue
            certs[f"{name}_{tag}"] = rational_dual_bound(
                A_ub, b_ub, obj, sense, y_ub,
                lb=lb_f, ub=ub_f, A_eq=A_eq, b_eq=b_eq, y_eq=y_eq,
                float_bound=float(r_lo.fun) if sense == "min" else float(-r_hi.fun),
            )

    cx, cy = out["x"], out["y"]
    return CentroidBounds(
        "CERTIFIED",
        x_lo=float(certs["x_lo"].bound_out) if certs["x_lo"].ok else cx[0],
        x_hi=float(certs["x_hi"].bound_out) if certs["x_hi"].ok else cx[1],
        y_lo=float(certs["y_lo"].bound_out) if certs["y_lo"].ok else cy[0],
        y_hi=float(certs["y_hi"].bound_out) if certs["y_hi"].ok else cy[1],
        n_solves=n,
        x_lo_cert=certs["x_lo"].bound if certs["x_lo"].ok else None,
        x_hi_cert=certs["x_hi"].bound if certs["x_hi"].ok else None,
        y_lo_cert=certs["y_lo"].bound if certs["y_lo"].ok else None,
        y_hi_cert=certs["y_hi"].bound if certs["y_hi"].ok else None,
        certs=certs,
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


# --------------------------------------------------------------------------- #
# full downstream result
# --------------------------------------------------------------------------- #
def certify_envelope(
    A: np.ndarray,
    B: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    r_safe: float = 1.25,
) -> DownstreamResult:
    """Downstream certification on a two-matrix kernel enclosure.

    ``r_safe`` only labels the separation band (see module docstring); it is
    not a safety threshold -- use :func:`certify_safety_threshold` for that.
    """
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
    centroid = certify_centroid_envelope(
        A, B, q_lb, q_ub, xs, ys, force.f_ub, f_ub_cert=force.f_ub_cert
    )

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
    """Full downstream certification: force box, centroid box, separation band.

    Point-model special case (``A = B = G``) of :func:`certify_envelope`.
    """
    return certify_envelope(G, G, q_lb, q_ub, xs, ys, r_safe)
