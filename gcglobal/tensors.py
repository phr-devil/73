"""Module 1 -- non-diagonal tensor field, eigenvalues and outward-rounded
single-point feasible sets.

Every grid node carries a symmetric 2x2 observation

    Y_ij = [[Y11, Y12],
            [Y12, Y22]]

with ``Y12 != 0`` allowed everywhere (oblique principal frame).  The front end
uses ``numpy.linalg.eigvalsh`` on the stacked ``(M, M, 2, 2)`` array; the back
end never trusts those floats: the exact rational brackets come from
:func:`gcglobal.exact.eigen_bounds`, are widened by ``delta_tot`` plus an
outward-rounding pad, clipped to ``[0, inf)`` and finally re-checked with exact
rational predicates.

    Q_tot(Y) = union_{k=1,2} ( [lam_k - delta_tot, lam_k + delta_tot] ∩ [0, inf) )

Two exact predicates are used, and the caller sees both:

* :func:`gcglobal.exact.has_eigenvalue_in_interval` -- square-root bracketing,
  used on every live branch;
* :func:`gcglobal.exact.merged_branch_gate` -- the characteristic-polynomial
  sign test of Lemma 1.1, applied *in addition* whenever the two widened
  brackets overlap (``hi_1 >= lo_2``) so that ``Q_tot`` is one merged interval.
  Overlapping brackets are the numerically indistinguishable / double-eigenvalue
  regime, and it is exactly there that a naive per-branch check could count one
  eigenvalue twice and lose another.  The merged interval is an *outward
  enclosure*, so the gate demands both eigenvalues inside it
  (``P(L) >= 0 and P(R) >= 0 and L <= T/2 <= R``); requiring two independent
  exact predicates to agree is what closes that leak.

From the raw bracket to the feasible set
----------------------------------------
The construction happens in two *separate* steps and the order matters:

1. **Enclosure** -- the raw outward bracket ``B_k = [lo_k, hi_k]`` (exact
   rationals, widened by ``delta_tot`` + ``ulp_pad_2x2``) is claimed to satisfy
   ``lam_k in B_k``.  *This is the proposition the exact gates verify*, and it is
   the only thing they may be applied to.
2. **Projection** -- the single-point feasible set is ``C_k = B_k cap [0, inf)``
   because the observed amplitude is physically non-negative.  Truncating an
   interval at ``0`` can only *remove* points, so ``C_k >= B_k cap [0, inf)``
   still holds for every admissible ``lam_k >= 0``; soundness is inherited by
   monotonicity and needs no new eigenvalue-in-interval argument.

Conflating the two steps is a category error and it fails loudly on real data:
for a compressed node ``lam_1 < 0 < hi_1``, the projected interval ``[0, hi_1]``
contains **no** eigenvalue at all (``lam_1`` is below it, ``lam_2`` above it), so
a gate run on the projected interval reports a failure on every such node --
even though the bracket is perfectly correct.  Synthetic fields with a
non-negative ``Y`` can never exercise that path; a nonlinear shell increment
(``lam_1 < 0`` on ~63/64 nodes, see ``benchmarks/``) exercises it everywhere.
For the same reason Lemma 1.1 is evaluated on the *raw* envelope
``[lo_1, hi_2]`` and the merged feasible interval is the projection of it.

Rows therefore carry **one or two** intervals in ascending order, never a
``None`` placeholder: a branch whose bracket sits entirely below zero is simply
not admissible at that node and contributes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Tuple

import numpy as np

from .exact import (
    brackets_overlap,
    eigen_bounds,
    has_eigenvalue_in_interval,
    merged_branch_gate,
    rat_down,
    rat_up,
    ulp_pad_2x2,
)
from .intervals import Interval

__all__ = ["TensorField", "GateReport"]


@dataclass
class GateReport:
    """Outcome of the rational verification gate of module 1."""

    n_nodes: int = 0
    n_branches: int = 0
    n_checked: int = 0
    n_failed: int = 0
    n_clipped: int = 0
    n_merged: int = 0
    n_merged_ok: int = 0
    n_merged_failed: int = 0
    max_float_dev: float = 0.0
    min_pad_margin: float = 0.0
    failures: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_failed == 0 and self.n_merged_failed == 0

    def summary(self) -> Dict[str, object]:
        return {
            "nodes": self.n_nodes,
            "branches": self.n_branches,
            "checked": self.n_checked,
            "failed": self.n_failed,
            "clipped_to_nonneg": self.n_clipped,
            "merged_nodes": self.n_merged,
            "merged_gate_ok": self.n_merged_ok,
            "merged_gate_failed": self.n_merged_failed,
            "max_float_dev": self.max_float_dev,
            "min_pad_margin": self.min_pad_margin,
            "ok": self.ok,
        }


class TensorField:
    """``M x M`` symmetric 2x2 tensor field with an error radius."""

    def __init__(self, Y11, Y12, Y22, delta_tot: float, h: float | None = None):
        self.Y11 = np.ascontiguousarray(Y11, dtype=float)
        self.Y12 = np.ascontiguousarray(Y12, dtype=float)
        self.Y22 = np.ascontiguousarray(Y22, dtype=float)
        if not (self.Y11.shape == self.Y12.shape == self.Y22.shape):
            raise ValueError("tensor components must share one (M, M) shape")
        if self.Y11.ndim != 2 or self.Y11.shape[0] != self.Y11.shape[1]:
            raise ValueError("tensor field must be an M x M grid")
        self.M = int(self.Y11.shape[0])
        self.delta_tot = float(delta_tot)
        self.h = float(1.0 / (self.M - 1)) if h is None else float(h)

        self._q_sets: List[Tuple[Interval, ...]] | None = None
        self._gate: GateReport | None = None
        self._lam: np.ndarray | None = None
        self._theta: np.ndarray | None = None

    # ------------------------------------------------------------------ util
    @property
    def n_nodes(self) -> int:
        return self.M * self.M

    def node_index(self, i: int, j: int) -> int:
        return i * self.M + j

    def coords(self) -> Tuple[np.ndarray, np.ndarray]:
        """Node coordinates in the unit square; entry ``[i, j]`` -> ``(x, y)``."""
        g = np.arange(self.M) * self.h
        X, Y = np.meshgrid(g, g, indexing="xy")
        return X, Y

    def stacked(self) -> np.ndarray:
        A = np.empty((self.M, self.M, 2, 2), dtype=float)
        A[..., 0, 0] = self.Y11
        A[..., 0, 1] = self.Y12
        A[..., 1, 0] = self.Y12
        A[..., 1, 1] = self.Y22
        return A

    # -------------------------------------------------------------- front end
    def eigenvalues(self) -> np.ndarray:
        """Ascending eigenvalues, shape ``(M, M, 2)`` (floating point)."""
        if self._lam is None:
            self._lam = np.linalg.eigvalsh(self.stacked())
        return self._lam

    def principal_angle(self) -> np.ndarray:
        """Angle (radians, mod pi) of the first principal axis -- diagnostic only.

        ``theta = 0.5 * atan2(2 Y12, Y11 - Y22)``.  Nothing in the constraint
        chain uses it any more (the drift is component-level); it is kept as an
        observational diagnostic so that a scenario can assert that its
        principal frame really is oblique at the declared angle.
        """
        if self._theta is None:
            num = 2.0 * self.Y12
            den = self.Y11 - self.Y22
            self._theta = 0.5 * np.arctan2(num, den)
        return self._theta

    # --------------------------------------------------------------- exact set
    def q_sets(self, eps_pad_extra: float = 0.0) -> List[Tuple[Interval, ...]]:
        """Exact rational ``Q_tot`` per node, as live intervals in ascending order.

        A row has two intervals when both spectral branches are admissible and
        separated, one interval when a branch is clipped away *or* when the two
        widened brackets overlap (merged case), and zero intervals when no
        branch survives -- which makes that node alone empty and drives the
        ``INFEASIBLE`` verdict.

        The exact gate runs on the **raw** outward bracket, before the projection
        onto ``[0, inf)``; the projection is sound by monotonicity and is not
        re-gated.  See the module docstring for why the order matters.

        ``eps_pad_extra`` is an additional outward pad (e.g. when the caller
        wants extra slack); the ulp-based pad is always applied.
        """
        if self._q_sets is not None and eps_pad_extra == 0.0:
            return self._q_sets

        lam_f = self.eigenvalues()
        delta = Fraction(self.delta_tot)
        extra = Fraction(eps_pad_extra)
        gate = GateReport(n_nodes=self.n_nodes, n_branches=2)

        out: List[Tuple[Interval, ...]] = []
        for i in range(self.M):
            for j in range(self.M):
                idx = self.node_index(i, j)
                a = Fraction(float(self.Y11[i, j]))
                b = Fraction(float(self.Y12[i, j]))
                d = Fraction(float(self.Y22[i, j]))
                pad = ulp_pad_2x2(a, b, d) + extra
                brackets = eigen_bounds(a, b, d)

                raw: List[Interval] = []
                live: List[Interval] = []
                for k, (lo_k, hi_k) in enumerate(brackets):
                    # outward widening: lower down, upper up, both by delta+pad
                    lo = rat_down(lo_k, delta + pad)
                    hi = rat_up(hi_k, delta + pad)
                    raw.append((lo, hi))

                    # --- step 1: verify the enclosure *before* any projection.
                    # A negative lam_k makes the projected [0, hi] contain no
                    # eigenvalue, so gating after the clamp would fire on every
                    # compressed node of a real shell increment.
                    gate.n_checked += 1
                    if not has_eigenvalue_in_interval(a, b, d, lo, hi):
                        gate.n_failed += 1
                        gate.failures.append((idx, k))
                    else:
                        margin = float(min(lo_k - lo, hi - hi_k))
                        gate.min_pad_margin = (
                            margin if gate.n_checked == 1 else min(gate.min_pad_margin, margin)
                        )

                    dev = float(abs(float(lam_f[i, j, k]) - (lo_k + hi_k) / 2))
                    gate.max_float_dev = max(gate.max_float_dev, dev)

                    # --- step 2: project onto the physical range [0, inf)
                    if hi < 0:
                        gate.n_clipped += 1
                        continue
                    if lo < 0:
                        lo = Fraction(0)
                        gate.n_clipped += 1
                    live.append((lo, hi))

                if len(live) == 2 and brackets_overlap(live[0], live[1]):
                    # --- merged / double-eigenvalue regime (Lemma 1.1)
                    gate.n_merged += 1
                    merged: Interval = (live[0][0], live[1][1])
                    # Lemma 1.1 is an enclosure claim about the *raw* spectral
                    # envelope, so it is evaluated there; the merged feasible
                    # interval is that envelope projected onto [0, inf).
                    envelope: Interval = (raw[0][0], raw[1][1])
                    ok_sqrt = has_eigenvalue_in_interval(a, b, d, envelope[0], envelope[1])
                    ok_poly = merged_branch_gate(a, b, d, envelope[0], envelope[1])
                    if ok_sqrt and ok_poly:
                        gate.n_merged_ok += 1
                    else:
                        gate.n_merged_failed += 1
                        # -1 marks "merged interval" in the failure list
                        gate.failures.append((idx, -1))
                    live = [merged]

                out.append(tuple(live))

        self._gate = gate
        if eps_pad_extra == 0.0:
            self._q_sets = out
        return out

    @property
    def gate(self) -> GateReport:
        if self._gate is None:
            self.q_sets()
        assert self._gate is not None
        return self._gate

    def rational_node(self, idx: int) -> Tuple[Fraction, Fraction, Fraction]:
        i, j = divmod(idx, self.M)
        return (
            Fraction(float(self.Y11[i, j])),
            Fraction(float(self.Y12[i, j])),
            Fraction(float(self.Y22[i, j])),
        )

    # ------------------------------------------------------------- constructor
    @classmethod
    def from_principal(
        cls,
        lam1: np.ndarray,
        lam2: np.ndarray,
        theta: np.ndarray,
        delta_tot: float,
        h: float | None = None,
    ) -> "TensorField":
        """Build ``Y`` from an oblique principal frame:

        ``Y = R(theta) diag(lam1, lam2) R(theta)^T`` so that
        ``Y12 = (lam1 - lam2) sin(theta) cos(theta)`` -- non-zero whenever the
        principal axes are oblique, which is the regime module 1 targets.
        """
        lam1 = np.asarray(lam1, dtype=float)
        lam2 = np.asarray(lam2, dtype=float)
        theta = np.asarray(theta, dtype=float)
        c, s = np.cos(theta), np.sin(theta)
        y11 = lam1 * c * c + lam2 * s * s
        y22 = lam1 * s * s + lam2 * c * c
        y12 = (lam1 - lam2) * s * c
        return cls(y11, y12, y22, delta_tot=delta_tot, h=h)

    @classmethod
    def from_isotropic_deviatoric(
        cls,
        iso: np.ndarray,
        dev: np.ndarray,
        theta: np.ndarray,
        delta_tot: float,
        h: float | None = None,
    ) -> "TensorField":
        """``Y = iso * I + dev * m(x) m(x)^T`` -- the Codazzi-legal family.

        ``iso`` is the *umbilic* (isotropic) part and may vary arbitrarily over
        the grid: it contributes ``grad(iso)`` to the Codazzi drift, which is a
        gradient, so it is integrability-neutral.  ``dev`` is the deviatoric
        amplitude along the principal axis ``m = (cos theta, sin theta)``; the
        field is Codazzi iff ``grad(dev)`` is perpendicular to ``m`` (i.e. ``dev``
        varies only along the ruling ``u = (-sin theta, cos theta)``).  Both
        eigenvalues are then exact: ``iso`` and ``iso + dev``.
        """
        iso = np.asarray(iso, dtype=float)
        dev = np.asarray(dev, dtype=float)
        theta = np.asarray(theta, dtype=float)
        c, s = np.cos(theta), np.sin(theta)
        y11 = iso + dev * c * c
        y22 = iso + dev * s * s
        y12 = dev * c * s
        return cls(y11, y12, y22, delta_tot=delta_tot, h=h)
