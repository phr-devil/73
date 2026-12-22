"""Unit tests for module 3: C-space trichotomy and back-substitution.

The envelope is now a *single* one (branch-free drift), so a node's feasible set
of ``C`` is the union of one interval per live spectral interval.
"""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from gcglobal.dcs import Envelope
from gcglobal.globalc import back_substitute, locate_conflicts, project_to_constant


def _env(L, U):
    n = len(L)
    return Envelope(
        L=[None if v is None else F(v) for v in L],
        U=[None if v is None else F(v) for v in U],
        abstained={i for i in range(n) if L[i] is None},
        unreachable_fwd=set(),
        unreachable_bwd=set(),
    )


def I(a, b=None):
    """Closed interval; ``I(x)`` is the degenerate ``[x, x]``."""
    return (F(a), F(a) if b is None else F(b))


def test_single_component():
    q = [(I(1, F(6, 5)),), (I(F(7, 5), F(17, 10)),)]
    env = _env([0, F(2, 5)], [0, F(2, 5)])
    fams, gc = project_to_constant(q, env, 2)
    # node1 is node0 shifted by 2/5, so both project onto [1, 6/5]
    assert gc.status == "SINGLE_COMPONENT"
    assert gc.c_set == (I(1, F(6, 5)),)
    assert gc.conflict_node is None


def test_infeasible_with_localised_conflict():
    q = [(I(1, F(11, 10)),), (I(5, F(51, 10)),)]
    env = _env([0, 0], [0, 0])
    fams, gc = project_to_constant(q, env, 2)
    assert gc.status == "INFEASIBLE"
    assert gc.conflict_node in (0, 1)


def test_ambiguous_two_intervals_per_node():
    """Both spectral intervals stay globally admissible -> two C candidates."""
    q = [(I(0, F(1, 10)), I(1, F(11, 10)))] * 2
    env = _env([0, 0], [0, 0])
    fams, gc = project_to_constant(q, env, 2)
    assert gc.status == "AMBIGUOUS_BRANCHES"
    assert len(gc.c_set) == 2
    assert gc.c_set[0][1] < gc.c_set[1][0]


def test_heterogeneous_second_interval_is_excluded():
    """Only the interval that *follows the drift* survives the intersection.

    This is the mechanism that replaces the removed ``'aligned'`` heuristic.
    Node 0 carries offset ``[0, 0]`` and offers ``[1, 1.1] ∪ [0, 0.1]``; node 1
    carries offset ``[2/5, 2/5]`` and offers the same two numbers shifted by the
    drift, ``[1.4, 1.5] ∪ [0, 0.1]``.  Projected onto ``C``:

    * drifting branch -> node 0 ``[1, 1.1]``, node 1 ``[1.4-2/5, 1.5-2/5] =
      [1, 1.1]`` -> intersection ``[1, 1.1]`` survives;
    * stationary branch -> node 0 ``[0, 0.1]``, node 1 ``[0-2/5, 0.1-2/5] =
      [-0.4, -0.3]`` -> empty intersection, dies.

    No branch label is ever consulted: the drift itself selects the branch.
    """
    q = [(I(1, F(11, 10)), I(0, F(1, 10))), (I(F(7, 5), F(3, 2)), I(0, F(1, 10)))]
    env = _env([0, F(2, 5)], [0, F(2, 5)])
    fams, gc = project_to_constant(q, env, 2)
    assert fams[0] == [I(1, F(11, 10)), I(0, F(1, 10))]
    assert fams[1] == [I(1, F(11, 10)), I(-F(2, 5), -F(3, 10))]
    assert gc.status == "SINGLE_COMPONENT"
    assert gc.c_set == (I(1, F(11, 10)),)


def test_abstained_node_voids_its_constraint():
    q = [(I(1, F(11, 10)),), (I(1, F(11, 10)),)]
    env = _env([0, None], [0, None])
    fams, gc = project_to_constant(q, env, 2)
    assert gc.n_abstained == 1
    assert gc.n_constrained == 1
    assert gc.status == "SINGLE_COMPONENT"


def test_empty_row_makes_the_system_infeasible():
    q = [(I(1, F(11, 10)),), ()]
    env = _env([0, 0], [0, 0])
    fams, gc = project_to_constant(q, env, 2)
    assert gc.status == "INFEASIBLE"
    assert gc.conflict_node == 1


def test_back_substitution_reanchors_on_the_data_interval():
    q = [(I(1, F(51, 50)),), (I(F(7, 5), F(71, 50)),)]
    env = _env([0, F(2, 5)], [0, F(2, 5)])
    fams, gc = project_to_constant(q, env, 2)
    assert gc.c_set == (I(1, F(51, 50)),)
    bs = back_substitute(gc, q, env, 2)
    # the graph band is far wider than the data interval, so Q wins
    assert bs.q_lb[0] == F(1) and bs.q_ub[0] == F(51, 50)
    assert bs.q_lb[1] == F(7, 5) and bs.q_ub[1] == F(71, 50)


def test_locate_conflicts_finds_the_cluster():
    fams = [[I(0, 1)], [I(0, 1)], [I(5, 6)], [I(5, 6)], [I(0, 1)]]
    idx = locate_conflicts(fams, limit=8)
    # both [5,6] families are irreconcilable with the [0,1] majority
    assert idx == [2, 3], idx
    assert all(fams[i] == [I(5, 6)] for i in idx)
