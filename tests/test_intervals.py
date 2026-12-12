"""Unit tests for the interval-set algebra and the C-space intersection."""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from gcglobal.intervals import (
    inter,
    intersect_families,
    is_empty,
    minkowski,
    negate,
    norm,
    point_in,
    shrink,
    span,
    union,
)


def I(a, b):
    return (F(a), F(b))


def test_norm_merges_touching_and_overlapping():
    s = norm([I(3, 4), I(0, 1), I(1, 2), I(10, 11)])
    assert s == (I(0, 2), I(3, 4), I(10, 11))


def test_inter_basic():
    A = (I(0, 5), I(8, 10))
    B = (I(3, 9),)
    assert inter(A, B) == (I(3, 5), I(8, 9))
    assert inter(A, ()) == ()


def test_union_and_negate_and_span():
    A = norm([I(0, 1), I(3, 4)])
    B = norm([I(1, 2)])
    assert union(A, B) == (I(0, 2), I(3, 4))
    assert negate(A) == (I(-4, -3), I(-1, 0))
    assert span(A) == 4


def test_minkowski_and_shrink():
    A = (I(0, 1),)
    B = (I(2, 3),)
    assert minkowski(A, B) == (I(2, 4),)
    assert shrink((I(0, 10),), (I(1, 2),)) == (I(-2, 9),)


def test_intersect_families_needs_the_union_not_max_min():
    """A naive ``max(lo)/min(hi)`` reduction would silently lose a component."""
    fam1 = [I(0, 10)]
    fam2 = [I(0, 1), I(9, 10)]
    got = intersect_families([fam1, fam2])
    assert len(got) == 2, got
    assert point_in(got, F(1, 2)) and point_in(got, F(19, 2))


def test_intersect_families_empties_on_conflict():
    assert is_empty(intersect_families([[I(0, 1)], [I(2, 3)]]))
    # an empty family means "this node admits nothing"
    assert is_empty(intersect_families([[I(0, 1)], []]))


def test_intersect_families_is_order_independent():
    fams = [[I(0, 5)], [I(3, 8), I(20, 21)], [I(4, 6)], [I(-1, 30)]]
    a = intersect_families(fams)
    b = intersect_families(list(reversed(fams)))
    assert a == b == (I(4, 5),)


def test_point_in_is_closed():
    s = (I(1, 2),)
    assert point_in(s, F(1)) and point_in(s, F(2)) and point_in(s, F(3, 2))
    assert not point_in(s, F(0)) and not point_in(s, F(21, 10))
