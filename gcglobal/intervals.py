"""Exact interval-set algebra on :class:`fractions.Fraction`.

An ``IntervalSet`` is a tuple of disjoint, sorted, **closed** intervals.  The
empty set is the empty tuple.  All operations are exact.

The point of this module is module 3 of the solver: every node imposes a
*union* of intervals on the global constant ``C`` (one interval per spectral
branch, plus one per connected component of the certified region).  Intersecting
``M^2`` such unions is not a ``max(lower)/min(upper)`` reduction -- that only
works when every family is a single interval.  We therefore reduce the
intersection family by family, which is exact and, because each family holds at
most a handful of intervals, runs in ``O(M^2 log M)`` including the endpoint
sorts.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Iterable, List, Sequence, Tuple

__all__ = [
    "Interval",
    "IntervalSet",
    "norm",
    "is_empty",
    "inter",
    "union",
    "union_all",
    "negate",
    "minkowski",
    "shrink",
    "point_in",
    "hull",
    "span",
    "intersect_families",
    "as_floats",
]

Interval = Tuple[Fraction, Fraction]
IntervalSet = Tuple[Interval, ...]


def _iv(lo, hi) -> Interval:
    lo = lo if isinstance(lo, Fraction) else Fraction(lo)
    hi = hi if isinstance(hi, Fraction) else Fraction(hi)
    if lo > hi:
        raise ValueError(f"degenerate interval ({lo}, {hi})")
    return (lo, hi)


def norm(intervals: Iterable[Interval]) -> IntervalSet:
    """Sort and merge overlapping/touching closed intervals."""
    items = sorted(intervals)
    out: List[Interval] = []
    for lo, hi in items:
        if out and lo <= out[-1][1]:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return tuple(out)


def is_empty(s: IntervalSet) -> bool:
    return len(s) == 0


def inter(A: IntervalSet, B: IntervalSet) -> IntervalSet:
    """Intersection of two interval sets."""
    out: List[Interval] = []
    i = j = 0
    while i < len(A) and j < len(B):
        lo = max(A[i][0], B[j][0])
        hi = min(A[i][1], B[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return tuple(out)


def union(A: IntervalSet, B: IntervalSet) -> IntervalSet:
    return norm(tuple(A) + tuple(B))


def union_all(sets: Sequence[IntervalSet]) -> IntervalSet:
    acc: IntervalSet = ()
    for s in sets:
        acc = union(acc, s)
    return acc


def negate(A: IntervalSet) -> IntervalSet:
    return tuple((-hi, -lo) for lo, hi in reversed(A))


def minkowski(A: IntervalSet, B: IntervalSet) -> IntervalSet:
    """Minkowski sum ``A + B`` (exact; quadratic in the interval counts)."""
    if not A or not B:
        return ()
    return norm((a_lo + b_lo, a_hi + b_hi) for a_lo, a_hi in A for b_lo, b_hi in B)


def shrink(A: IntervalSet, B: IntervalSet) -> IntervalSet:
    """Minkowski difference ``A - B`` = ``A + (-B)``."""
    return minkowski(A, negate(B))


def point_in(A: IntervalSet, x) -> bool:
    x = x if isinstance(x, Fraction) else Fraction(x)
    for lo, hi in A:
        if lo <= x <= hi:
            return True
    return False


def hull(A: IntervalSet):
    """Smallest single interval containing ``A`` (``None`` if empty)."""
    if not A:
        return None
    return (A[0][0], A[-1][1])


def span(A: IntervalSet) -> Fraction:
    h = hull(A)
    return Fraction(0) if h is None else h[1] - h[0]


def intersect_families(families: Sequence[Sequence[Interval]]) -> IntervalSet:
    """``intersect_i  union(families[i])``.

    Each family is the per-node feasible set of ``C`` -- a union of closed
    intervals, one per spectral branch.  An empty family pins ``C`` to the empty
    set immediately (that node has no admissible amplitude at all).

    Complexity: ``sum_i (|S_{i-1}| + |family_i|) log(...)``.  With at most a
    couple of intervals per family this is ``O(M^2 log M)`` dominated by the
    endpoint sorts inside :func:`norm`, and ``O(M^2)`` in practice.
    """
    if not families:
        return ()
    acc: IntervalSet = ()
    first = True
    for fam in families:
        if not fam:
            return ()
        cur = norm(fam)
        if first:
            acc = cur
            first = False
        else:
            acc = inter(acc, cur)
        if not acc:
            return ()
    return acc


def as_floats(A: IntervalSet) -> List[Tuple[float, float]]:
    return [(float(lo), float(hi)) for lo, hi in A]
