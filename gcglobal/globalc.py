"""Module 3 -- projection of every node onto the global-constant axis ``C``,
interval intersection, and full back-substitution.

Each node ``u`` and each of its live spectral intervals ``Q_{u,k}`` constrains
``C`` through the -- now **unique, branch-free** -- relative-potential envelope:

    q_u in Q_{u,k}  and  q_u - C in [L(u), U(u)]
    ==>  C in Q_{u,k} - [L(u), U(u)] = [lo_k - U, hi_k - L]

The per-node feasible set of ``C`` is the *union* over the node's live
intervals; the global set is the intersection of those unions.  Because the
union matters, the reduction is not a ``max/min`` collapse -- it is done family
by family by :func:`intervals.intersect_families`.

Automatic branch disambiguation
------------------------------
There is no branch label, no reference axis, no alignment heuristic.  A spectral
branch survives globally only if its *spatial variation* is the one the drift
integrated: the envelope carries the Codazzi increments, so the projected set of
branch ``k`` is pinned near ``q(u0) + (lam_k(u) - lam_{k'}(u))`` differences, and
only the branch whose variation matches the drift keeps a non-empty intersection
everywhere.

* heterogeneous background curvature -> the second branch drifts away from the
  envelope and its intersection becomes empty -> **SINGLE_COMPONENT** ``C``;
* constant cylinder -> both branches are spatially constant, both stay feasible
  -> **AMBIGUOUS_BRANCHES** with two exactly separated components.

Three outcomes are reported explicitly:

* ``INFEASIBLE``            -- ``C_global`` is empty (no single amplitude field
                              explains all nodes); the culprit node is located;
* ``AMBIGUOUS_BRANCHES``    -- ``C_global`` is a union of several disconnected
                              intervals;
* ``SINGLE_COMPONENT``                -- one connected interval, handed to
                              :func:`back_substitute`.

A node whose branch is abstained (unreachable across a cut) contributes
``(-inf, +inf)`` and therefore voids its constraint entirely: dropping the
constraint is the only *sound* action, since keeping a partial constraint would
silently shrink the feasible set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .dcs import Envelope
from .intervals import (
    Interval,
    IntervalSet,
    inter,
    intersect_families,
    is_empty,
    norm,
    span,
)

__all__ = ["GlobalConstant", "project_to_constant", "back_substitute", "BackSubstitution"]


@dataclass
class GlobalConstant:
    c_set: IntervalSet
    status: str
    n_constrained: int
    n_abstained: int
    n_branch_intervals: int
    span: float
    conflict_node: Optional[int] = None
    conflict_nodes: List[int] = field(default_factory=list)
    constrained_nodes: List[int] = field(default_factory=list)

    @property
    def unique_interval(self) -> Optional[Interval]:
        return self.c_set[0] if self.status == "SINGLE_COMPONENT" else None


@dataclass
class BackSubstitution:
    """Per-node certified envelope, plus one envelope per ``C`` component."""

    q_lb: List[Optional[Fraction]]
    q_ub: List[Optional[Fraction]]
    per_component: List[Dict[str, object]] = field(default_factory=list)


def locate_conflict(families: Sequence[Sequence[Interval]]) -> Optional[int]:
    """Index of the first family whose addition empties the intersection.

    ``INFEASIBLE`` is only useful if it says *where*: this walks the same
    reduction as :func:`intersect_families` and reports the culprit.
    """
    acc: IntervalSet = ()
    first = True
    for i, fam in enumerate(families):
        if not fam:
            return i
        cur = norm(fam)
        acc = cur if first else inter(acc, cur)
        first = False
        if not acc:
            return i
    return None


def locate_conflicts(families: Sequence[Sequence[Interval]], limit: int = 8) -> List[int]:
    """All mutually inconsistent families, peeled off greedily.

    Each round removes the family that empties the running intersection and
    continues with the rest, so one call returns the whole cluster of culprits
    instead of a single (ordering dependent) one.
    """
    idx = list(range(len(families)))
    out: List[int] = []
    while len(out) < limit and idx:
        c = locate_conflict([families[i] for i in idx])
        if c is None:
            break
        out.append(idx.pop(c))
    return out


def project_to_constant(
    q_ivs: Sequence[Sequence[Interval]],
    env: Envelope,
    n_nodes: int,
) -> Tuple[List[List[Interval]], GlobalConstant]:
    """Map all node intervals onto the ``C`` axis and intersect."""
    families: List[List[Interval]] = []
    nodes_used: List[int] = []
    abstained: Set[int] = set()
    n_intervals = 0

    for u in range(n_nodes):
        ivs = q_ivs[u]
        if not ivs:
            # no admissible amplitude anywhere -> this node alone closes C
            families.append([])
            nodes_used.append(u)
            continue
        if u in env.abstained:
            # unbounded offset -> this branch allows any C -> no constraint
            abstained.add(u)
            continue
        L, U = env.L[u], env.U[u]
        assert L is not None and U is not None
        fam = [(lo - U, hi - L) for lo, hi in ivs]
        n_intervals += len(fam)
        families.append(fam)
        nodes_used.append(u)

    c_set = intersect_families(families)
    conflict: Optional[int] = None
    conflicts: List[int] = []
    if is_empty(c_set) and families:
        ids = locate_conflicts(families, limit=max(4, min(16, len(families))))
        conflicts = [nodes_used[i] for i in ids]
        conflict = conflicts[0] if conflicts else None

    if not families:
        status = "MUST_ABSTAIN"
    elif is_empty(c_set):
        status = "INFEASIBLE"
    elif len(c_set) > 1:
        status = "AMBIGUOUS_BRANCHES"
    else:
        status = "SINGLE_COMPONENT"

    gc = GlobalConstant(
        c_set=c_set,
        status=status,
        n_constrained=len(families),
        n_abstained=len(abstained),
        n_branch_intervals=n_intervals,
        span=float(span(c_set)),
        conflict_node=conflict,
        conflict_nodes=conflicts,
        constrained_nodes=nodes_used,
    )
    return families, gc


def back_substitute(
    gc: GlobalConstant,
    q_ivs: Sequence[Sequence[Interval]],
    env: Envelope,
    n_nodes: int,
) -> BackSubstitution:
    """``q_u = C + offset`` for every admissible ``C``, then re-anchor on ``Q_u``.

    For one connected component ``[c1, c2]`` of ``C_global``, the amplitudes
    reachable at ``u`` through interval ``k`` are ``[c1 + L, c2 + U] ∩ Q_{u,k}``;
    the certified node envelope is the hull over the live intervals.  Because
    ``C_global`` is a subset of each node's projected set, this interval is
    automatically contained in ``Q_u`` -- the data interval, not the graph, is
    what keeps the final band tight (``2 delta_tot``).
    """
    q_lb: List[Optional[Fraction]] = [None] * n_nodes
    q_ub: List[Optional[Fraction]] = [None] * n_nodes
    per_component: List[Dict[str, object]] = []

    if gc.status in ("INFEASIBLE", "MUST_ABSTAIN"):
        return BackSubstitution(q_lb=q_lb, q_ub=q_ub, per_component=[])

    for c_lo, c_hi in gc.c_set:
        comp_lb: List[Optional[Fraction]] = [None] * n_nodes
        comp_ub: List[Optional[Fraction]] = [None] * n_nodes
        for u in range(n_nodes):
            if u in env.abstained:
                continue
            L, U = env.L[u], env.U[u]
            if L is None or U is None:
                continue
            lbs: List[Fraction] = []
            ubs: List[Fraction] = []
            for lo_k, hi_k in q_ivs[u]:
                # q in (C + [L, U]) ∩ Q_k over the whole component [c_lo, c_hi]
                lb = max(c_lo + L, lo_k)
                ub = min(c_hi + U, hi_k)
                if lb > ub:
                    continue
                lbs.append(lb)
                ubs.append(ub)
            if not lbs:
                continue
            comp_lb[u] = min(lbs)
            comp_ub[u] = max(ubs)

        per_component.append(
            {
                "c_interval": (c_lo, c_hi),
                "q_lb": comp_lb,
                "q_ub": comp_ub,
            }
        )

        for u in range(n_nodes):
            if comp_lb[u] is None:
                continue
            if q_lb[u] is None or comp_lb[u] < q_lb[u]:
                q_lb[u] = comp_lb[u]
            if q_ub[u] is None or comp_ub[u] > q_ub[u]:
                q_ub[u] = comp_ub[u]

    return BackSubstitution(q_lb=q_lb, q_ub=q_ub, per_component=per_component)
