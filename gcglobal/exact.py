"""Exact rational primitives for the GC-Global certification chain.

Design rule of this layer
-------------------------
Everything that ends up inside a certificate is carried on
:class:`fractions.Fraction`.  Floating point is used **only** for the fast
front end (eigvalsh, shortest paths).  Every float -> rational conversion is
*outward rounded*:

* lower bounds are rounded **down** onto a fixed dyadic grid,
* upper bounds are rounded **up** onto the same grid,
* an explicit rounding-error budget (``eps_pad``) is folded in *before* the
  rounding, so the rational enclosure is guaranteed to be a superset of the
  exact real value even if ``eigvalsh`` returned an answer off by a few ulp.

Nothing here ever compares irrational numbers: the sign of
``sqrt(Delta) - r`` is decided by comparing ``Delta`` against ``r*r``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Tuple

__all__ = [
    "F0",
    "GRID",
    "rat_down",
    "rat_up",
    "ulp_pad_2x2",
    "sqrt_bounds",
    "eigen_bounds",
    "has_eigenvalue_in_interval",
    "characteristic_poly",
    "merged_branch_gate",
    "brackets_overlap",
]

F0 = Fraction(0)

#: Denominator of the dyadic grid used by outward rounding (2**48 ~ 3.5e-15).
GRID = 1 << 48

#: Denominator used when bracketing a square root exactly (matches GRID, so the
#: sqrt bracket never costs more precision than the outward-rounding grid).
SQRT_DEN = 1 << 48


def _f(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


def rat_down(x, pad=F0, grid: int = GRID) -> Fraction:
    """Largest grid point ``<= x - pad`` (exact, outward towards -inf)."""
    v = _f(x) - _f(pad)
    return Fraction(math.floor(v * grid), grid)


def rat_up(x, pad=F0, grid: int = GRID) -> Fraction:
    """Smallest grid point ``>= x + pad`` (exact, outward towards +inf)."""
    v = _f(x) + _f(pad)
    return Fraction(math.ceil(v * grid), grid)


def ulp_pad_2x2(a, b, d, ulps: float = 8.0) -> Fraction:
    """Rigorous rounding budget for ``eigvalsh`` on a 2x2 symmetric matrix.

    ``eigvalsh`` is backward stable: the computed eigenvalues are the exact
    eigenvalues of a matrix within ``c * eps * ||Y||``.  With the Frobenius
    scale ``|a| + |b| + |d|`` and a generous constant ``ulps`` this budget
    dominates the perturbation, so the padded enclosure can never lose a real
    eigenvalue.
    """
    scale = abs(float(a)) + abs(float(b)) + abs(float(d)) + 1.0
    return rat_up(ulps * 2.0 ** -52 * scale)


def sqrt_bounds(D: Fraction, den: int = SQRT_DEN) -> Tuple[Fraction, Fraction]:
    """Rational bracket ``lo <= sqrt(D) <= hi`` for ``D >= 0`` (exact)."""
    if D < 0:
        raise ValueError("sqrt_bounds requires D >= 0")
    n = math.floor(D * den * den)
    s = math.isqrt(n)
    # sqrt(n/den^2) <= sqrt(D) < sqrt((n+1)/den^2)
    # and isqrt(n)/den <= sqrt(n)/den,  sqrt(n+1) <= isqrt(n)+1
    return Fraction(s, den), Fraction(s + 1, den)


def eigen_bounds(a, b, d) -> Tuple[Tuple[Fraction, Fraction], Tuple[Fraction, Fraction]]:
    """Exact rational brackets of the two eigenvalues of ``[[a,b],[b,d]]``.

    Returns ``((lo1, hi1), (lo2, hi2))`` with ``lo1 <= lam1 <= hi1 <= lo2 <= lam2 <= hi2``
    (ascending branch order).  ``lam = m +- sqrt(Delta)``, ``m = (a+d)/2``,
    ``Delta = ((a-d)/2)^2 + b^2`` -- no irrational arithmetic anywhere.
    """
    a, b, d = _f(a), _f(b), _f(d)
    m = (a + d) / 2
    delta = ((a - d) / 2) ** 2 + b * b
    s_lo, s_hi = sqrt_bounds(delta)
    return ((m - s_hi, m - s_lo), (m + s_lo, m + s_hi))


def _sqrt_in_closed(D: Fraction, lo: Fraction, hi: Fraction) -> bool:
    """Decide ``lo <= sqrt(D) <= hi`` exactly, for ``D >= 0``."""
    if lo > hi:
        return False
    if hi < 0:
        return False  # sqrt(D) >= 0 > hi
    if lo <= 0:
        return D <= hi * hi  # lower side automatic, upper side by squaring
    if lo * lo > D:
        return False
    return D <= hi * hi


def has_eigenvalue_in_interval(a, b, d, lo, hi) -> bool:
    """**Exact** predicate: does ``[[a,b],[b,d]]`` have an eigenvalue in ``[lo, hi]``?

    This is the verification gate of module 1.  It answers with pure rational
    comparisons, therefore it is immune to the floating-point rounding that
    produced ``lo``/``hi``.  Both branches are tested, so the predicate is
    branch-agnostic (it answers "some eigenvalue", which is what soundness of
    the single-point feasible set requires).
    """
    a, b, d = _f(a), _f(b), _f(d)
    lo, hi = _f(lo), _f(hi)
    m = (a + d) / 2
    delta = ((a - d) / 2) ** 2 + b * b
    # branch +: m + sqrt(delta) in [lo, hi]  <=>  sqrt(delta) in [lo-m, hi-m]
    if _sqrt_in_closed(delta, lo - m, hi - m):
        return True
    # branch -: m - sqrt(delta) in [lo, hi]  <=>  sqrt(delta) in [m-hi, m-lo]
    return _sqrt_in_closed(delta, m - hi, m - lo)


# ---------------------------------------------------------------------------
# Merged-branch gate (Lemma 1.1, overlap / double-eigenvalue regime)
# ---------------------------------------------------------------------------


def characteristic_poly(a, b, d, x) -> Fraction:
    """``P_Y(x) = x^2 - T x + D`` with ``T = a + d``, ``D = a d - b^2`` (exact).

    ``P_Y`` is the characteristic polynomial of ``[[a, b], [b, d]]``; its roots
    are the two eigenvalues and it is the only object the merged-branch gate
    needs -- no square root, no floating point.
    """
    a, b, d, x = _f(a), _f(b), _f(d), _f(x)
    return x * x - (a + d) * x + (a * d - b * b)


def brackets_overlap(
    lower: Tuple[Fraction, Fraction], upper: Tuple[Fraction, Fraction]
) -> bool:
    """Do the two widened spectral brackets overlap (``hi_1 >= lo_2``)?"""
    return _f(lower[1]) >= _f(upper[0])


def merged_branch_gate(a, b, d, lo, hi) -> bool:
    """**Exact** gate for the *merged* single-interval regime.

    Used when the two widened brackets overlap (``R_1 >= L_2``) so that
    ``Q_tot`` is the single interval ``[L, R] = [lo, hi]``.  The merged interval
    is an *outward enclosure*: it must contain **both** eigenvalues, i.e.

        L <= lam_1 <= lam_2 <= R .

    Lemma 1.1 gives the exact rational necessary-and-sufficient criterion, which
    is the triple conjunction below and nothing weaker:

        P_Y(L) >= 0   and   P_Y(R) >= 0   and   L <= T/2 <= R .

    Why it is necessary *and* sufficient:

    * ``P_Y`` is a convex parabola with vertex ``T/2``, negative strictly
      between the two roots and non-negative outside them;
    * if both roots lie in ``[L, R]`` then ``T/2 = (lam_1 + lam_2)/2`` lies in
      ``[L, R]`` (so the third conjunct is necessary), and both ends lie outside
      the root interval (so ``P_Y >= 0`` at both ends is necessary);
    * conversely, with ``T/2`` in ``[L, R]``, ``P_Y(L) >= 0`` forces
      ``L <= lam_1`` (the alternative ``L >= lam_2`` contradicts ``L <= T/2``),
      and symmetrically ``R >= lam_2`` -- so both roots are enclosed.

    A weaker ``or`` test would let an interval that contains only one root pass;
    that is exactly the leak this gate exists to close (e.g. roots ``{1, 3}``
    with the interval ``[1.1, 3.1]`` misses ``lam_1 = 1`` and must fail).

    When the vertex falls outside ``[lo, hi]`` both endpoints sit on the same
    monotone branch of ``P_Y`` and at most one root can be inside, so the
    enclosure requirement is unsatisfiable -- the function returns ``False``.
    Everything is exact rational arithmetic, and ``T`` is compared via ``2*lo``
    and ``2*hi`` so that no division occurs.

    This predicate is deliberately *independent* of
    :func:`has_eigenvalue_in_interval` (polynomial signs vs. square-root
    bracketing): the merged nodes require both to agree, which is what makes
    the merged case leak-free.  Note the two answer different questions --
    ``has_eigenvalue_in_interval`` asks "some eigenvalue", this one asks "all
    eigenvalues" -- so the implication is one-way:
    ``merged_branch_gate ==> has_eigenvalue_in_interval``.
    """
    a, b, d = _f(a), _f(b), _f(d)
    lo, hi = _f(lo), _f(hi)
    if lo > hi:
        return False
    T = a + d
    if not (2 * lo <= T <= 2 * hi):
        # vertex outside the interval: at most one root can be enclosed
        return False
    return characteristic_poly(a, b, d, lo) >= 0 and characteristic_poly(a, b, d, hi) >= 0
