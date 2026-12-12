"""Unit tests for the exact rational layer (module 1's verification gate)."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from gcglobal.exact import (
    brackets_overlap,
    characteristic_poly,
    eigen_bounds,
    has_eigenvalue_in_interval,
    merged_branch_gate,
    rat_down,
    rat_up,
    sqrt_bounds,
    ulp_pad_2x2,
)


def _lam(a, b, d):
    M = np.array([[float(a), float(b)], [float(b), float(d)]])
    return np.linalg.eigvalsh(M)


def test_outward_rounding_direction():
    rng = random.Random(0)
    for _ in range(500):
        x = rng.uniform(-5, 5)
        pad = Fraction(rng.randint(0, 10), 1000)
        lo = rat_down(x, pad)
        hi = rat_up(x, pad)
        assert lo <= Fraction(x) - pad
        assert hi >= Fraction(x) + pad
        # grid membership
        assert (lo * (1 << 48)).denominator == 1
        assert (hi * (1 << 48)).denominator == 1


def test_sqrt_bounds_are_sound():
    rng = random.Random(1)
    for _ in range(300):
        num = Fraction(rng.randint(0, 10**6), rng.randint(1, 10**3))
        lo, hi = sqrt_bounds(num)
        s = math.sqrt(float(num))
        assert float(lo) <= s + 1e-12
        assert float(hi) >= s - 1e-12
        # exact: lo^2 <= num <= hi^2
        assert lo * lo <= num <= hi * hi


def test_eigen_bounds_bracket_the_eigenvalues():
    rng = random.Random(2)
    for _ in range(300):
        a, b, d = (Fraction(rng.uniform(-2, 2)) for _ in range(3))
        br = eigen_bounds(a, b, d)
        lam = _lam(a, b, d)
        assert float(br[0][0]) <= lam[0] + 1e-9
        assert float(br[0][1]) >= lam[0] - 1e-9
        assert float(br[1][0]) <= lam[1] + 1e-9
        assert float(br[1][1]) >= lam[1] - 1e-9
        # ordered and nested
        assert br[0][0] <= br[0][1] <= br[1][0] <= br[1][1]


def test_predicate_accepts_its_own_bracket():
    rng = random.Random(3)
    for _ in range(300):
        a, b, d = (Fraction(rng.uniform(-2, 2)) for _ in range(3))
        for lo, hi in eigen_bounds(a, b, d):
            assert has_eigenvalue_in_interval(a, b, d, lo, hi)


def test_predicate_rejects_the_gap_between_branches():
    a, b, d = Fraction(2), Fraction(1), Fraction(2)  # eigenvalues 1 and 3
    assert has_eigenvalue_in_interval(a, b, d, Fraction(3), Fraction(3))
    assert has_eigenvalue_in_interval(a, b, d, Fraction(1), Fraction(1))
    assert not has_eigenvalue_in_interval(a, b, d, Fraction(3, 2), Fraction(5, 2))
    assert not has_eigenvalue_in_interval(a, b, d, Fraction(4), Fraction(9))
    assert not has_eigenvalue_in_interval(a, b, d, Fraction(-9), Fraction(1, 2))


def test_predicate_matches_bruteforce_on_random_intervals():
    rng = random.Random(4)
    checked = 0
    for _ in range(400):
        a, b, d = (Fraction(rng.uniform(-2, 2)) for _ in range(3))
        lam = _lam(a, b, d)
        p, q = sorted((rng.uniform(-3, 3), rng.uniform(-3, 3)))
        # skip intervals whose boundary is within float noise of an eigenvalue
        if min(abs(p - lam[0]), abs(p - lam[1]), abs(q - lam[0]), abs(q - lam[1])) < 1e-9:
            continue
        expect = any(p <= x <= q for x in lam)
        got = has_eigenvalue_in_interval(a, b, d, Fraction(p), Fraction(q))
        assert got == expect, (float(a), float(b), float(d), p, q, lam)
        checked += 1
    assert checked > 300


def test_padding_never_drops_a_true_eigenvalue():
    """The practical fear: eigvalsh lands a few ulp away and we clip a branch."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        a, b, d = rng.normal(size=3)
        pad = ulp_pad_2x2(a, b, d)
        lam = _lam(a, b, d)
        for k in range(2):
            lo = rat_down(Fraction(float(lam[k])), pad + Fraction(1, 10**6))
            hi = rat_up(Fraction(float(lam[k])), pad + Fraction(1, 10**6))
            assert has_eigenvalue_in_interval(
                Fraction(float(a)), Fraction(float(b)), Fraction(float(d)), lo, hi
            )


# ---------------------------------------------------------------------------
# Merged-branch gate (Lemma 1.1) -- the overlap / double-eigenvalue regime
# ---------------------------------------------------------------------------


def test_characteristic_poly_has_the_eigenvalues_as_roots():
    rng = random.Random(6)
    for _ in range(200):
        a, b, d = (Fraction(rng.uniform(-3, 3)) for _ in range(3))
        lam = _lam(a, b, d)
        for k in range(2):
            # P_Y(lam_k) = 0 in exact arithmetic only if lam_k were rational,
            # so evaluate via the bracketing intervals instead of the floats.
            lo, hi = eigen_bounds(a, b, d)[k]
            p_lo = characteristic_poly(a, b, d, lo)
            p_hi = characteristic_poly(a, b, d, hi)
            # the root lies in [lo, hi] => the parabola must not have the same
            # sign at both ends (unless it touches zero inside)
            assert not (p_lo > 0 and p_hi > 0), (float(a), float(b), float(d), lam)


def test_characteristic_poly_is_the_trace_determinant_identity():
    a, b, d = Fraction(3), Fraction(2), Fraction(-1)
    x = Fraction(5)
    assert characteristic_poly(a, b, d, x) == x * x - (a + d) * x + (a * d - b * b)
    # P(0) = det
    assert characteristic_poly(a, b, d, 0) == a * d - b * b


def test_brackets_overlap_detects_touching_sets():
    assert brackets_overlap((Fraction(0), Fraction(1)), (Fraction(1), Fraction(2)))
    assert brackets_overlap((Fraction(0), Fraction(3)), (Fraction(1), Fraction(2)))
    assert not brackets_overlap((Fraction(0), Fraction(1)), (Fraction(2), Fraction(3)))


def test_merged_gate_accepts_a_merged_interval_holding_both_roots():
    """``[[2,0],[0,0]]``: eigenvalues 0 and 2, merged bracket ``[-1/10, 21/10]``."""
    a, b, d = Fraction(2), Fraction(0), Fraction(2 - 2)
    assert merged_branch_gate(a, b, d, Fraction(-1, 10), Fraction(21, 10))
    # both exact predicates must agree -- they are independent by construction
    assert has_eigenvalue_in_interval(a, b, d, Fraction(-1, 10), Fraction(21, 10))


def test_merged_gate_rejects_an_interval_that_misses_one_root():
    """Roots ``{1, 3}``: ``[1.1, 3.1]`` drops ``lam_1 = 1`` -> not an enclosure.

    ``P_Y(1.1) < 0 < P_Y(3.1)``, so the old ``or`` test accepted it.  The merged
    interval is by definition an *outward* enclosure of both eigenvalues, so
    this is a gate failure, not a tolerated one-sided bracket.
    """
    a, b, d = Fraction(2), Fraction(1), Fraction(2)  # T = 4, roots 1 and 3
    lo, hi = Fraction(11, 10), Fraction(31, 10)
    assert characteristic_poly(a, b, d, lo) < 0  # below lam_1
    assert characteristic_poly(a, b, d, hi) > 0  # above lam_2
    assert not merged_branch_gate(a, b, d, lo, hi)
    # ... even though "some eigenvalue" *is* inside
    assert has_eigenvalue_in_interval(a, b, d, lo, hi)


def test_merged_gate_accepts_a_true_enclosure_and_rejects_a_one_sided_one():
    """The three cases of the specification, side by side (roots ``{1, 3}``)."""
    a, b, d = Fraction(2), Fraction(1), Fraction(2)
    assert merged_branch_gate(a, b, d, Fraction(9, 10), Fraction(31, 10))  # [0.9, 3.1] encloses both
    assert not merged_branch_gate(a, b, d, Fraction(11, 10), Fraction(31, 10))  # [1.1, 3.1] misses lam_1
    assert not merged_branch_gate(a, b, d, Fraction(9, 10), Fraction(29, 10))  # [0.9, 2.9] misses lam_2
    # and the excluded cases are exactly the ones whose P_Y is negative at an end
    assert characteristic_poly(a, b, d, Fraction(9, 10)) > 0
    assert characteristic_poly(a, b, d, Fraction(29, 10)) < 0


def test_merged_gate_rejects_an_interval_in_the_spectral_gap():
    """``[[2,1],[1,2]]`` has eigenvalues 1 and 3; ``[3/2, 5/2]`` holds neither."""
    a, b, d = Fraction(2), Fraction(1), Fraction(2)
    lo, hi = Fraction(3, 2), Fraction(5, 2)
    assert characteristic_poly(a, b, d, lo) < 0
    assert characteristic_poly(a, b, d, hi) < 0
    assert not merged_branch_gate(a, b, d, lo, hi)
    assert not has_eigenvalue_in_interval(a, b, d, lo, hi)


def test_merged_gate_accepts_the_double_eigenvalue_limit():
    """``Y = c I``: the two branches coincide; the merged interval is a point."""
    c = Fraction(7, 4)
    a, b, d = c, Fraction(0), c
    assert merged_branch_gate(a, b, d, c, c)
    assert has_eigenvalue_in_interval(a, b, d, c, c)
    # a sliver just above the double eigenvalue holds neither root
    assert not merged_branch_gate(a, b, d, c + Fraction(1, 100), c + Fraction(2, 100))
    assert not has_eigenvalue_in_interval(a, b, d, c + Fraction(1, 100), c + Fraction(2, 100))


def test_merged_gate_returns_false_when_the_vertex_leaves_the_interval():
    """Vertex outside ``[L, R]`` makes the enclosure unsatisfiable.

    Both roots in ``[L, R]`` implies ``T/2 = (lam_1 + lam_2)/2`` in ``[L, R]``,
    so a vertex outside the interval can enclose *at most one* root -- even when
    that one root is comfortably inside.  The gate must refuse.
    """
    a, b, d = Fraction(2), Fraction(1), Fraction(2)  # roots 1, 3; vertex 2
    lo, hi = Fraction(1, 2), Fraction(3, 2)  # holds 1 only, vertex 2 > hi
    assert characteristic_poly(a, b, d, lo) > 0
    assert characteristic_poly(a, b, d, hi) < 0
    assert not merged_branch_gate(a, b, d, lo, hi)
    assert has_eigenvalue_in_interval(a, b, d, lo, hi)  # the sqrt gate is one-sided

    a, b, d = Fraction(-2), Fraction(1), Fraction(-2)  # roots -3, -1; vertex -2
    lo, hi = Fraction(-3, 2), Fraction(-1, 2)  # holds -1 only, vertex -2 < lo
    assert not merged_branch_gate(a, b, d, lo, hi)
    assert has_eigenvalue_in_interval(a, b, d, lo, hi)


def test_merged_gate_implies_the_sqrt_gate_on_random_intervals():
    """Enclosing *both* roots is strictly stronger than containing *one*.

    ``has_eigenvalue_in_interval`` brackets a square root and answers "some
    eigenvalue"; ``merged_branch_gate`` answers "all eigenvalues".  The
    one-way implication is what makes the merged case leak-free, and the strict
    gap is what makes the ``and`` version of Lemma 1.1 load-bearing.
    """
    rng = random.Random(7)
    checked = 0
    strict = 0
    for _ in range(400):
        a, b, d = (Fraction(rng.uniform(-2, 2)) for _ in range(3))
        lo, hi = sorted((Fraction(rng.uniform(-3, 3)), Fraction(rng.uniform(-3, 3))))
        lam = _lam(a, b, d)
        # skip intervals whose boundary sits within float noise of a root
        if min(
            abs(float(lo) - lam[0]), abs(float(lo) - lam[1]),
            abs(float(hi) - lam[0]), abs(float(hi) - lam[1]),
        ) < 1e-6:
            continue
        both = all(float(lo) <= x <= float(hi) for x in lam)
        some = any(float(lo) <= x <= float(hi) for x in lam)
        got = merged_branch_gate(a, b, d, lo, hi)
        assert got == both, (float(a), float(b), float(d), float(lo), float(hi), lam)
        assert has_eigenvalue_in_interval(a, b, d, lo, hi) == some
        if got:
            assert some  # implication: all => some
        if some and not both:
            strict += 1
        checked += 1
    assert checked > 300
    assert strict > 5  # the one-sided cases really do occur
