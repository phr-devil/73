"""Module 2 -- all-path difference-constraint solve with negative-cycle handling.

The constraint system is a standard difference-constraint system

    x_v - x_u <= c_uv        (one arc per directed edge)

so the tightest relative-potential envelope around a root ``u0`` is

    U(u) = d(u0 -> u)        (forward shortest paths)
    L(u) = -d(u -> u0)       (backward shortest paths)

and ``q_u in [C + L(u), C + U(u)]`` with ``C = q_{u0}``.

``dist`` is a floating-point quantity, so before it becomes a certificate it is
widened outward by a rigorous summation-error bound and rounded onto the dyadic
grid.  A node that is not reachable (because a violated region was cut away)
gets ``L = U = None`` and is reported as abstained instead of being silently
given an infinite (i.e. vacuous) envelope.

Negative cycles are *not* raised as crashes: :func:`spfa` returns a
:class:`NegativeCycle` record with the offending arcs, which the solver uses for
either local abstention or adaptive local relaxation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .exact import rat_down, rat_up

__all__ = ["NegativeCycle", "Envelope", "spfa", "bellman_ford", "envelopes", "cycle_weight"]

Arc = Tuple[int, int, float, int]  # tail, head, weight, edge id


@dataclass
class NegativeCycle:
    nodes: List[int] = field(default_factory=list)
    edges: List[int] = field(default_factory=list)
    weight: float = float("-inf")
    source: int = -1

    def as_dict(self) -> Dict[str, object]:
        return {"nodes": self.nodes, "edges": self.edges, "weight": self.weight}


@dataclass
class Envelope:
    """Per-node relative potential envelope plus abstention bookkeeping."""

    L: List[Optional[Fraction]]
    U: List[Optional[Fraction]]
    abstained: Set[int]
    unreachable_fwd: Set[int]
    unreachable_bwd: Set[int]
    neg_forward: Optional[NegativeCycle] = None
    neg_backward: Optional[NegativeCycle] = None

    @property
    def clean(self) -> bool:
        return self.neg_forward is None and self.neg_backward is None

    @classmethod
    def all_abstained(cls, n: int) -> "Envelope":
        """Placeholder for a branch that carries no constraint anywhere."""
        return cls(
            L=[None] * n,
            U=[None] * n,
            abstained=set(range(n)),
            unreachable_fwd=set(range(n)),
            unreachable_bwd=set(range(n)),
        )


def _adjacency(n: int, arcs: Sequence[Arc]) -> List[List[Tuple[int, float, int]]]:
    adj: List[List[Tuple[int, float, int]]] = [[] for _ in range(n)]
    for a, b, w, e in arcs:
        adj[a].append((b, w, e))
    return adj


def _extract_cycle(pred: List[int], pedge: List[int], start: int, n: int):
    x = start
    for _ in range(n):
        if pred[x] < 0:
            return None
        x = pred[x]
    cyc_nodes: List[int] = [x]
    cyc_edges: List[int] = []
    cur = x
    while True:
        e = pedge[cur]
        cur = pred[cur]
        if cur < 0:
            return None
        cyc_edges.append(e)
        if cur == x:
            break
        cyc_nodes.append(cur)
    cyc_nodes.reverse()
    cyc_edges.reverse()
    return cyc_nodes, cyc_edges


def cycle_weight(arcs: Sequence[Arc], nodes: Sequence[int], edges: Sequence[int]) -> float:
    """Total weight of the directed cycle described by ``nodes``/``edges``."""
    lookup = {(a, b): w for a, b, w, _ in arcs}
    total = 0.0
    m = len(nodes)
    for k in range(m):
        a = nodes[k]
        b = nodes[(k + 1) % m]
        for cand in ((a, b), (b, a)):
            if cand in lookup:
                total += lookup[cand]
                break
    return total


def spfa(n: int, arcs: Sequence[Arc], source: int):
    """Shortest paths by SPFA.  Returns ``(dist, neg_cycle_or_None)``.

    ``dist[i]`` is ``inf`` when ``i`` is unreachable from ``source``.  A
    relaxation count of ``n`` on a node proves a negative cycle; the predicate
    then reconstructs it from the predecessor tree.
    """
    adj = _adjacency(n, arcs)
    INF = float("inf")
    dist = [INF] * n
    pred = [-1] * n
    pedge = [-1] * n
    cnt = [0] * n
    inq = bytearray(n)

    dist[source] = 0.0
    dq = deque([source])
    inq[source] = 1
    while dq:
        u = dq.popleft()
        inq[u] = 0
        du = dist[u]
        for v, w, e in adj[u]:
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = u
                pedge[v] = e
                cnt[v] += 1
                if cnt[v] >= n:
                    found = _extract_cycle(pred, pedge, v, n)
                    if found is None:
                        continue
                    nodes, edges = found
                    return dist, NegativeCycle(
                        nodes=nodes,
                        edges=edges,
                        weight=cycle_weight(arcs, nodes, edges),
                        source=source,
                    )
                if not inq[v]:
                    inq[v] = 1
                    dq.append(v)
    return dist, None


def bellman_ford(n: int, arcs: Sequence[Arc], source: int, early_exit: bool = True):
    """Reference ``O(V E)`` implementation (used to cross-check :func:`spfa`).

    ``early_exit=False`` forces the full ``n - 1`` sweeps, i.e. the *worst case*
    the ``O(M^4)`` complexity claim refers to (``V * E = M^2 * 2M^2``).  With
    ``early_exit=True`` it converges after ``O(diameter)`` sweeps, which is what
    makes SPFA the fast path in practice.
    """
    INF = float("inf")
    dist = [INF] * n
    dist[source] = 0.0
    for _ in range(n - 1):
        changed = False
        for a, b, w, _e in arcs:
            if dist[a] < INF and dist[a] + w < dist[b]:
                dist[b] = dist[a] + w
                changed = True
        if early_exit and not changed:
            return dist, None
    for a, b, w, e in arcs:
        if dist[a] < INF and dist[a] + w < dist[b]:
            return dist, NegativeCycle(nodes=[a, b], edges=[e], weight=dist[a] + w - dist[b])
    return dist, None


def envelopes(
    n: int,
    arcs: Sequence[Arc],
    root: int,
    w_max: float,
    pad_ulps: float = 16.0,
) -> Envelope:
    """Forward + backward SPFA -> outward-rounded ``[L(u), U(u)]``.

    The summation-error bound is ``pad_ulps * eps * (|path| bound)`` with the
    path length bounded by ``n`` and each term by ``w_max + max|dist|``; it is a
    strict over-estimate of the accumulated float error of any simple path,
    hence the rational endpoints can only move outwards.
    """
    fwd, neg_f = spfa(n, arcs, root)
    rev = [(b, a, w, e) for a, b, w, e in arcs]
    bwd, neg_b = spfa(n, rev, root)

    if neg_f is not None or neg_b is not None:
        # A negative cycle means the relative potential is -inf along the
        # affected routes: no finite envelope exists, so the only sound answer
        # is "unbounded everywhere on this branch".
        return Envelope(
            L=[None] * n,
            U=[None] * n,
            abstained=set(range(n)),
            unreachable_fwd=set(range(n)),
            unreachable_bwd=set(range(n)),
            neg_forward=neg_f,
            neg_backward=neg_b,
        )

    finite = [d for d in fwd if d < float("inf")] + [d for d in bwd if d < float("inf")]
    d_max = max((abs(d) for d in finite), default=0.0)
    per_term = abs(w_max) + d_max
    pad = Fraction(max(pad_ulps * 2.0 ** -52 * (n + 2) * per_term, 1e-300))

    L: List[Optional[Fraction]] = [None] * n
    U: List[Optional[Fraction]] = [None] * n
    unreach_f: Set[int] = set()
    unreach_b: Set[int] = set()

    for u in range(n):
        if fwd[u] < float("inf"):
            U[u] = rat_up(fwd[u], pad)
        else:
            unreach_f.add(u)
        if bwd[u] < float("inf"):
            L[u] = rat_down(-bwd[u], pad)
        else:
            unreach_b.add(u)

    abstained = unreach_f | unreach_b
    for u in abstained:
        L[u] = None
        U[u] = None

    return Envelope(
        L=L,
        U=U,
        abstained=abstained,
        unreachable_fwd=unreach_f,
        unreachable_bwd=unreach_b,
        neg_forward=neg_f,
        neg_backward=neg_b,
    )
