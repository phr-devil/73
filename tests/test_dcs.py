"""Unit tests for the difference-constraint solver (module 2)."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from gcglobal.dcs import bellman_ford, envelopes, spfa


def _random_positive_graph(n, extra, rng):
    arcs = []
    for i in range(n - 1):
        arcs.append((i, i + 1, rng.uniform(0.1, 1.0), len(arcs)))
        arcs.append((i + 1, i, rng.uniform(0.1, 1.0), len(arcs)))
    for _ in range(extra):
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a != b:
            arcs.append((a, b, rng.uniform(0.1, 1.0), len(arcs)))
    return arcs


def test_spfa_matches_bellman_ford():
    rng = random.Random(0)
    for trial in range(20):
        n = rng.randrange(3, 14)
        arcs = _random_positive_graph(n, rng.randrange(0, 8), rng)
        d1, neg1 = spfa(n, arcs, 0)
        d2, neg2 = bellman_ford(n, arcs, 0, early_exit=True)
        d3, neg3 = bellman_ford(n, arcs, 0, early_exit=False)
        assert neg1 is None and neg2 is None and neg3 is None
        for a, b, c in zip(d1, d2, d3):
            assert abs(a - b) < 1e-9 and abs(a - c) < 1e-9


def test_negative_cycle_is_detected_and_extracted():
    # 0 -> 1 -> 2 -> 0 with total weight -0.5
    arcs = [
        (0, 1, 0.1, 0),
        (1, 2, 0.1, 1),
        (2, 0, -0.7, 2),
        (0, 2, 5.0, 3),
        (2, 1, 5.0, 4),
    ]
    dist, neg = spfa(4, arcs, 0)
    assert neg is not None
    assert neg.weight < 0
    assert set(neg.nodes) <= {0, 1, 2}
    assert len(neg.nodes) >= 2


def test_negative_cycle_does_not_raise():
    arcs = [(0, 1, -2.0, 0), (1, 0, -2.0, 1)]
    dist, neg = spfa(2, arcs, 0)
    assert neg is not None and neg.weight < 0


def test_envelope_contains_any_feasible_potential():
    """If a potential satisfies every arc, it must sit inside the envelope."""
    rng = random.Random(3)
    n = 9
    arcs = _random_positive_graph(n, 6, rng)
    x = [rng.uniform(0, 1) for _ in range(n)]
    # rewrite arc weights as slack: w = (x_v - x_u) + margin  -> x is feasible
    arcs2 = [(a, b, (x[b] - x[a]) + rng.uniform(0.0, 0.05), e) for a, b, w, e in arcs]
    env = envelopes(n, arcs2, 0, w_max=1.0)
    assert env.clean
    for u in range(n):
        assert env.L[u] is not None and env.U[u] is not None
        offset = x[u] - x[0]
        assert env.L[u] <= offset <= env.U[u]


def test_unreachable_nodes_are_abstained_not_infinite():
    arcs = [(0, 1, 1.0, 0), (1, 0, 1.0, 1)]
    env = envelopes(3, arcs, 0, w_max=2.0)
    assert 2 in env.abstained
    assert env.L[2] is None and env.U[2] is None
    assert env.L[1] is not None


def test_envelope_padding_is_outward():
    arcs = [(0, 1, 1.0, 0), (1, 0, 1.0, 1)]
    env = envelopes(2, arcs, 0, w_max=1.0)
    assert env.U[1] >= Fraction(1)
    assert env.L[1] <= Fraction(-1)

