"""``GC-Global`` orchestrator -- the four modules wired together.

    TensorField (M x M, oblique)
        |  module 1: eigvalsh + outward-rational Q_tot, exact gate (two predicates)
        v
    EdgeGraph (E edges, ONE component-level Codazzi drift + budget)
        |  module 2: forward/backward SPFA, negative-cycle policy
        v
    Envelope  ->  module 3: C-space intersection over the per-node spectral union
        |  module 4: HiGHS force/centroid LPs, overload verdict
        v
    SolveResult

There is exactly one relative-potential envelope: the drift ``d_e`` is a
component-level Codazzi increment, independent of the spectral branches, so
module 3 resolves the branch ambiguity from the *data* (by intersection) rather
than from an axis assumption.

The solver never raises on a negative cycle.  Instead it records a
``MODEL_FALSIFIED`` warning with the offending arcs and then applies the
configured policy:

``abstain``
    cut the offending nodes out of the graph, recompute, and report the
    disconnected nodes as ``MUST_ABSTAIN``.  Removing constraints only ever
    *widens* the feasible set, so every surviving envelope stays sound.

``relax``
    inflate ``w_e`` on exactly the arcs of the detected cycle (geometric
    inflation up to a cap) until the circulation is absorbed, then finish the
    conservative certification of the whole grid.  Inflating a tolerance only
    ever widens the enclosure -- sound, but it must be reported, which is why
    the relaxed edges travel with the result.

``raise``
    re-raise as :class:`NegativeCycleError` for callers that want the strict
    contract.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .codazzi import EdgeGraph, build_edge_graph
from .dcs import Envelope, NegativeCycle, envelopes
from .downstream import DownstreamResult, certify
from .globalc import GlobalConstant, back_substitute, project_to_constant
from .intervals import Interval, IntervalSet, as_floats
from .tensors import TensorField

__all__ = ["SolveOptions", "NodeCert", "SolveResult", "GCSolver", "NegativeCycleError"]


class NegativeCycleError(RuntimeError):
    def __init__(self, cycle: NegativeCycle):
        super().__init__(f"negative cycle: weight={cycle.weight:.6g}")
        self.cycle = cycle


@dataclass
class SolveOptions:
    delta_tot: float = 1e-3
    eps_pad_extra: float = 0.0
    root: Tuple[int, int] = (0, 0)
    policy: str = "abstain"  # 'abstain' | 'relax' | 'raise'
    relax_factor: float = 2.0
    relax_max_iter: int = 64
    relax_cap_factor: float = 1e5
    r_safe: float = 1.25
    kernel: Optional[np.ndarray] = None
    coordinates: Optional[Tuple[np.ndarray, np.ndarray]] = None
    pad_ulps: float = 16.0
    #: Codazzi stencil: ``'A'`` first order everywhere (needs ``c2``),
    #: ``'B'`` trapezoid on the interior edges (needs ``c3``, tighter).
    scheme: str = "A"
    #: A-priori ``C^2`` / ``C^3`` regularity moduli of the observed components
    #: (see :func:`gcglobal.codazzi.calibrate`).
    c2: float = 1.0
    c3: float = 1.0
    #: Floor on the local stretch rate used in the truncation term.  ``d_e`` is a
    #: difference *of* differences, so its Taylor remainder survives where the
    #: stretch rate vanishes; flooring only widens ``w_e``.
    zeta_floor: float = 0.5
    #: How many times ``policy='relax'`` may widen the local budget around a
    #: ``C``-space conflict node before it gives up and reports ``INFEASIBLE``.
    conflict_relax_iter: int = 12
    #: Extra per-edge tolerance added to ``w_e`` (Proposition 2's discrete
    #: non-isometry remainder, see :func:`gcglobal.codazzi.noniso_edge_budget`).
    #: Widening only: it can never make an accepted field look falsified.
    extra_edge_w: Optional[np.ndarray] = None


def _incidence(graph: EdgeGraph) -> List[List[int]]:
    inc: List[List[int]] = [[] for _ in range(graph.n_nodes)]
    for e in range(graph.n_edges):
        inc[int(graph.eu[e])].append(e)
        inc[int(graph.ev[e])].append(e)
    return inc


@dataclass
class NodeCert:
    index: int
    q_lb: Optional[Fraction]
    q_ub: Optional[Fraction]
    status: str  # 'CERTIFIED' | 'MUST_ABSTAIN'

    def as_floats(self) -> Tuple[Optional[float], Optional[float]]:
        return (
            None if self.q_lb is None else float(self.q_lb),
            None if self.q_ub is None else float(self.q_ub),
        )


@dataclass
class SolveResult:
    M: int
    status: str
    c_status: str
    c_set: IntervalSet
    node_certs: List[NodeCert]
    downstream: Optional[DownstreamResult]
    falsified: List[Dict[str, object]]
    diagnostics: Dict[str, object] = field(default_factory=dict)
    relaxed_edges: List[int] = field(default_factory=list)
    abstained_nodes: List[int] = field(default_factory=list)

    @property
    def q_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(q_lb, q_ub, cert_mask)`` as float arrays over the grid."""
        M = self.M
        lo = np.full(M * M, np.nan)
        hi = np.full(M * M, np.nan)
        ok = np.zeros(M * M, dtype=bool)
        for c in self.node_certs:
            if c.q_lb is not None and c.q_ub is not None:
                lo[c.index] = float(c.q_lb)
                hi[c.index] = float(c.q_ub)
                ok[c.index] = True
        return lo.reshape(M, M), hi.reshape(M, M), ok.reshape(M, M)

    @property
    def timings(self) -> Dict[str, float]:
        """Per-stage wall clock in milliseconds."""
        return dict(self.diagnostics.get("timings_ms", {}))  # type: ignore[arg-type]

    @property
    def core_ms(self) -> float:
        """Modules 1-3 only: the exact-rational + path-machinery part."""
        return float(
            sum(
                self.timings.get(k, 0.0)
                for k in ("module1_ms", "codazzi_ms", "module2_ms", "module3_ms")
            )
        )

    def c_interval(self) -> Optional[Tuple[float, float]]:
        if len(self.c_set) == 1:
            return (float(self.c_set[0][0]), float(self.c_set[0][1]))
        return None

    def c_components(self) -> List[Tuple[float, float]]:
        return [(float(lo), float(hi)) for lo, hi in self.c_set]


class GCSolver:
    def __init__(self, field: TensorField, options: SolveOptions | None = None):
        self.field = field
        self.opt = options or SolveOptions(delta_tot=field.delta_tot)
        self.graph: Optional[EdgeGraph] = None

    # ------------------------------------------------------------------ stage
    def _run(
        self, graph: EdgeGraph, root: int, w: np.ndarray, w_max: float, alive: Optional[Set[int]] = None
    ) -> Envelope:
        arcs = []
        for e in range(graph.n_edges):
            u, v = int(graph.eu[e]), int(graph.ev[e])
            if alive is not None and (u in alive or v in alive):
                continue
            d = float(graph.drift[e])
            we = float(w[e])
            arcs.append((u, v, d + we, e))
            arcs.append((v, u, -d + we, e))
        return envelopes(
            graph.n_nodes,
            arcs,
            root,
            w_max=max(w_max, float(np.max(w)) if w.size else 0.0),
            pad_ulps=self.opt.pad_ulps,
        )

    def _abstain(
        self, graph: EdgeGraph, root: int, w: np.ndarray, w_max: float
    ) -> Tuple[Envelope, List[int], List[int], List[Dict[str, object]]]:
        """Cut the offending cells out of the graph, then certify the rest.

        Removal only *widens* the feasible set, so every surviving envelope is
        sound.  The cut is localised by the plaquette test (a cell whose
        circulation exceeds its four budgets cannot be integrable) rather than by
        the negative cycle itself: Bellman-Ford's cycle usually runs from the
        root to the defect, and cutting that path would amputate the healthy
        half of the grid.  The root is never cut -- it anchors ``C``.
        """
        records: List[Dict[str, object]] = []
        cut: Set[int] = set()
        env = self._run(graph, root, w, w_max)
        limit = min(graph.n_nodes, 4 * graph.M + 4)
        for _ in range(limit):
            cyc = env.neg_forward or env.neg_backward
            if cyc is None:
                break
            bad = graph.violating_nodes(w) - cut - {root}
            if not bad:
                bad = set(cyc.nodes) - cut - {root}
            if not bad:
                break
            cut |= bad
            records.append(
                {
                    "mode": "abstain",
                    "cycle_nodes": list(cyc.nodes),
                    "cycle_edges": list(cyc.edges),
                    "cycle_weight": float(cyc.weight),
                    "cut": sorted(bad),
                    "localized": [(u // graph.M, u % graph.M) for u in sorted(bad)],
                }
            )
            env = self._run(graph, root, w, w_max, alive=cut)

        abstain = sorted(env.abstained)
        if abstain:
            records.append(
                {
                    "mode": "abstain",
                    "abstained_nodes": abstain,
                    "localized": [(u // graph.M, u % graph.M) for u in abstain],
                }
            )
        return env, [], sorted(cut), records

    def _resolve(
        self, graph: EdgeGraph, root: int, w_base: np.ndarray
    ) -> Tuple[Envelope, List[int], List[int], List[Dict[str, object]]]:
        """Compute the envelope, applying the negative-cycle policy."""
        w_max = float(np.max(w_base)) if w_base.size else 0.0

        if self.opt.policy == "raise":
            env = self._run(graph, root, w_base, w_max)
            for cyc in (env.neg_forward, env.neg_backward):
                if cyc is not None:
                    raise NegativeCycleError(cyc)
            return env, [], [], []

        if self.opt.policy == "abstain":
            return self._abstain(graph, root, w_base, w_max)

        if self.opt.policy == "relax":
            w = w_base.astype(float).copy()
            cap = float(self.opt.relax_cap_factor) * float(np.max(w_base) + 1e-300)
            relaxed: List[int] = []
            records: List[Dict[str, object]] = []
            env = self._run(graph, root, w, w_max)
            for it in range(self.opt.relax_max_iter):
                cyc = env.neg_forward or env.neg_backward
                if cyc is None:
                    break
                touched = sorted({int(e) for e in cyc.edges})
                if not touched:
                    break
                # targeted inflation: pick the factor that turns *this* cycle
                # non-negative in one step instead of doubling blindly (blind
                # doubling chases the cycle around the defect).
                need = -float(cyc.weight)
                sum_w = float(sum(w[e] for e in touched)) or 1e-300
                factor = 1.0 + (1.5 * need + 1e-12) / sum_w
                for e in touched:
                    w[e] = min(w[e] * factor, cap)
                    if e not in relaxed:
                        relaxed.append(e)
                records.append(
                    {
                        "mode": "relax",
                        "iteration": it,
                        "cycle_nodes": list(cyc.nodes),
                        "cycle_edges": touched,
                        "cycle_weight": float(cyc.weight),
                        "inflate": float(factor),
                        "localized": [(u // graph.M, u % graph.M) for u in cyc.nodes],
                    }
                )
                env = self._run(graph, root, w, w_max)

            if env.neg_forward is not None or env.neg_backward is not None:
                # The relaxation budget was exhausted while the graph is still
                # inconsistent.  Certifying on top of an inconsistent graph
                # would be unsound, so fall back to local abstention (which is
                # sound by construction) and say so.
                records.append(
                    {
                        "mode": "relax",
                        "failed": True,
                        "note": "relaxation did not converge; degraded to local abstention",
                    }
                )
                env, _, cut, recs = self._abstain(graph, root, w, w_max)
                records.extend(recs)
                return env, sorted(relaxed), cut, records
            return env, sorted(relaxed), [], records

        raise ValueError(f"unknown negative-cycle policy {self.opt.policy!r}")

    # ------------------------------------------------------------------- main
    def solve(self) -> SolveResult:
        t0 = time.perf_counter()
        field = self.field
        M = field.M
        n = M * M
        marks: Dict[str, float] = {}

        q_sets = field.q_sets(self.opt.eps_pad_extra)
        gate = field.gate
        marks["module1_ms"] = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        graph = build_edge_graph(
            field,
            self.opt.delta_tot,
            scheme=self.opt.scheme,
            c2=self.opt.c2,
            c3=self.opt.c3,
            zeta_floor=self.opt.zeta_floor,
            w_extra=self.opt.extra_edge_w,
        )
        self.graph = graph
        marks["codazzi_ms"] = (time.perf_counter() - t1) * 1e3

        i0, j0 = self.opt.root
        root = i0 * M + j0
        w = graph.w.astype(float).copy()

        env: Optional[Envelope] = None
        falsified: List[Dict[str, object]] = []
        relaxed_all: List[int] = []
        cut_all: Set[int] = set()
        gc: Optional[GlobalConstant] = None
        bs = None
        incidents = _incidence(graph)
        marks["module2_ms"] = 0.0
        marks["module3_ms"] = 0.0

        for attempt in range(self.opt.conflict_relax_iter + 1):
            t_b = time.perf_counter()
            env, relaxed, cut, branch_recs = self._resolve(graph, root, w)
            falsified.extend(branch_recs)
            for e in relaxed:
                if e not in relaxed_all:
                    relaxed_all.append(int(e))
            cut_all.update(cut)
            marks["module2_ms"] += (time.perf_counter() - t_b) * 1e3

            t_c = time.perf_counter()
            _, gc = project_to_constant(q_sets, env, n)
            bs = back_substitute(gc, q_sets, env, n)
            marks["module3_ms"] += (time.perf_counter() - t_c) * 1e3

            if gc.status != "INFEASIBLE" or self.opt.policy != "relax":
                break
            if attempt == self.opt.conflict_relax_iter:
                break
            cu = gc.conflict_node
            if cu is None:
                break
            targets = gc.conflict_nodes or [cu]
            touched_set: Set[int] = set()
            for t in targets:
                if 0 <= t < len(incidents):
                    touched_set.update(incidents[t])
            if not touched_set:
                break
            # conflict-driven local relaxation: the amplitude at these nodes
            # cannot be reconciled with one global constant, so widen exactly
            # the local stretch budget that carries them and re-run.  Widening
            # is a weakening of the model, hence every envelope stays sound.
            touched = sorted(touched_set)
            cap = float(self.opt.relax_cap_factor) * float(np.max(w) + 1e-300)
            for e in touched:
                w[e] = min(w[e] * self.opt.relax_factor, cap)
                if e not in relaxed_all:
                    relaxed_all.append(int(e))
            falsified.append(
                {
                    "mode": "relax_conflict",
                    "iteration": attempt,
                    "conflict_node": int(cu),
                    "conflict_nodes": [int(t) for t in targets],
                    "localized": [(t // graph.M, t % graph.M) for t in targets],
                    "edges": [int(e) for e in touched],
                }
            )

        assert gc is not None and bs is not None and env is not None

        node_certs: List[NodeCert] = []
        for u in range(n):
            if bs.q_lb[u] is None or bs.q_ub[u] is None:
                node_certs.append(NodeCert(u, None, None, "MUST_ABSTAIN"))
            else:
                node_certs.append(NodeCert(u, bs.q_lb[u], bs.q_ub[u], "CERTIFIED"))

        # ------------------------------------------------------------ module 4
        downstream: Optional[DownstreamResult] = None
        marks["module4_ms"] = 0.0
        if self.opt.kernel is not None and gc.status in ("SINGLE_COMPONENT", "AMBIGUOUS_BRANCHES"):
            t4 = time.perf_counter()
            G = np.asarray(self.opt.kernel, dtype=float)
            if G.shape != (n, n):
                raise ValueError(f"kernel must be {n}x{n}, got {G.shape}")
            X, Y = self.opt.coordinates if self.opt.coordinates is not None else field.coords()
            xs = X.ravel()
            ys = Y.ravel()

            lo = np.full(n, -np.inf)
            hi = np.full(n, np.inf)
            mask = np.zeros(n, dtype=bool)
            for c in node_certs:
                if c.q_lb is not None and c.q_ub is not None:
                    lo[c.index] = float(c.q_lb)
                    hi[c.index] = float(c.q_ub)
                    mask[c.index] = True

            if mask.any():
                sub = np.flatnonzero(mask)
                downstream = certify(G[sub], lo[sub], hi[sub], xs, ys, self.opt.r_safe)
            marks["module4_ms"] = (time.perf_counter() - t4) * 1e3

        # ------------------------------------------------------------- status
        degraded = bool(falsified)
        if downstream is not None and degraded and downstream.verdict == "SEPARATED":
            # a falsified/relaxed patch anywhere on the grid forbids a clean
            # "separated" claim: the guarantees there rest on an inflated
            # tolerance, so the conservative verdict is abstention.
            downstream = replace(downstream, verdict="MUST_ABSTAIN")

        if not gate.ok:
            status = "GATE_FAILED"
        elif falsified:
            status = "MODEL_FALSIFIED"
        elif gc.status == "INFEASIBLE":
            status = "INFEASIBLE"
        elif gc.status == "AMBIGUOUS_BRANCHES":
            status = "AMBIGUOUS_BRANCHES"
        elif gc.status == "MUST_ABSTAIN":
            status = "MUST_ABSTAIN"
        else:
            status = "CERTIFIED"

        abstained = [c.index for c in node_certs if c.status != "CERTIFIED"]

        diag: Dict[str, object] = {
            "gate": gate.summary(),
            "timings_ms": marks,
            "total_ms": (time.perf_counter() - t0) * 1e3,
            "tolerance": graph.tolerance_report(),
            "scheme": graph.scheme,
            "c2": graph.c2,
            "c3": graph.c3,
            "zeta_floor": graph.zeta_floor,
            "c_set": as_floats(gc.c_set),
            "c_status": gc.status,
            "c_components": len(gc.c_set),
            "n_constrained": gc.n_constrained,
            "n_abstained": gc.n_abstained,
            "conflict_node": gc.conflict_node,
            "n_branch_intervals": gc.n_branch_intervals,
            "n_nodes": n,
            "delta_tot": self.opt.delta_tot,
            "policy": self.opt.policy,
            "root": (i0, j0),
            "degraded": degraded,
            "relaxed_edges": relaxed_all,
            "downstream": None if downstream is None else downstream.as_dict(),
        }
        if downstream is not None:
            diag["n_lp_solves"] = downstream.force.n_solves + downstream.centroid.n_solves

        return SolveResult(
            M=M,
            status=status,
            c_status=gc.status,
            c_set=gc.c_set,
            node_certs=node_certs,
            downstream=downstream,
            falsified=falsified,
            diagnostics=diag,
            relaxed_edges=relaxed_all,
            abstained_nodes=abstained,
        )
