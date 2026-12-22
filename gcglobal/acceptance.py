"""Acceptance suites for the GC-Global solver.

Five scenarios, each returning a plain dict so that both the CLI report
(``run_acceptance.py``) and the pytest wrappers can consume it:

1. :func:`acceptance_oblique_bend` -- oblique (37 deg) non-uniformly bent
   developable patch under a two-point press.  **No branch assumption**: the
   unique ``C`` must fall out of the C-space intersection alone.  Full-node
   coverage of ``q``, ``F`` and the contact centroid plus the exact-rational
   audit.
2. :func:`benchmark_scaling` -- ``M in {4, 8, 12, 16}`` wall clock per frame,
   with fitted exponents for the exact/path core and for the reference
   Bellman-Ford (the ``O(M^4)`` claim).
3. :func:`acceptance_negative_cycle` -- deviatoric over-stretch in one corner
   (falsifying) against an isotropic over-stretch control (integrability-neutral,
   must *not* be falsified), in both degradation policies.
4. :func:`acceptance_constant_cylinder` -- constant curvature: both spectral
   branches are spatially constant, so the honest answer is
   ``AMBIGUOUS_BRANCHES`` with two exactly separated components.
5. :func:`compare_schemes` -- scheme A (first order, ``C^2``) vs scheme B
   (trapezoid interior, ``C^3``) at ``M = 12``: budget width, envelope width,
   measured truncation, ``C`` width and wall clock.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .codazzi import build_edge_graph, calibrate
from .dcs import bellman_ford
from .solver import GCSolver, SolveOptions
from .synthetic import Scenario, inject_defect, make_cylinder, make_scenario
from .verify import summarize, verify

__all__ = [
    "acceptance_oblique_bend",
    "benchmark_scaling",
    "acceptance_negative_cycle",
    "acceptance_constant_cylinder",
    "compare_schemes",
]


def _solve(scn: Scenario, **kw) -> Tuple[object, float]:
    opt = SolveOptions(
        delta_tot=scn.delta_tot,
        kernel=kw.pop("kernel", scn.G0),
        coordinates=kw.pop("coordinates", (scn.X, scn.Y)),
        **kw,
    )
    t = time.perf_counter()
    res = GCSolver(scn.fresh_field(), opt).solve()
    return res, (time.perf_counter() - t) * 1e3


def _scheme_stats(field, q_true: np.ndarray, delta: float, scheme: str, c2: float, c3: float) -> Dict[str, float]:
    """Per-edge drift residual against the truth, and its budget slack."""
    g = build_edge_graph(field, delta, scheme=scheme, c2=c2, c3=c3)
    resid = np.empty(g.n_edges)
    for e in range(g.n_edges):
        u, v = int(g.eu[e]), int(g.ev[e])
        resid[e] = abs(float(g.drift[e]) - (float(q_true[v]) - float(q_true[u])))
    return {
        "w_mean": float(np.mean(g.w)),
        "w_max": float(np.max(g.w)),
        "resid_max": float(resid.max()),
        "resid_over_w": float((resid / g.w).max()),
        "slack_min": float((g.w - resid).min()),
    }


# --------------------------------------------------------------------------- 1
def acceptance_oblique_bend(
    M: int = 12,
    delta_tot: float = 3e-4,
    seed: int = 7,
    r_safe: float = 1.25,
    scheme: str = "A",
) -> Dict[str, object]:
    scn = make_scenario(M=M, delta_tot=delta_tot, seed=seed)
    cal = calibrate(scn.field)
    res, ms = _solve(scn, scheme=scheme, c2=cal["c2"], c3=cal["c3"], r_safe=r_safe)
    audit = verify(scn, res)
    summ = summarize(res)
    lo, hi, ok = res.q_arrays

    th = np.rad2deg(scn.field.principal_angle())
    th_dev = np.abs(((th - 37.0 + 90.0) % 180.0) - 90.0)

    checks: Dict[str, bool] = {}
    checks["oblique_Y12_nonzero"] = bool(np.all(np.abs(scn.field.Y12) > 0.0))
    checks["principal_axis_at_37deg"] = bool(th_dev.max() < 5.0)
    checks["field_is_nonuniform"] = bool(
        np.ptp(scn.lam2) > 0.3 and np.ptp(scn.lam1) > 0.1
    )
    checks["gate_ok"] = bool(scn.field.gate.ok)
    checks["status_certified"] = res.status == "CERTIFIED"
    # the whole point of the refactor: unique C with *no* alignment assumption
    checks["C_single_component_without_alignment"] = res.c_status == "SINGLE_COMPONENT" and len(res.c_set) == 1
    checks["q_covered_100pct"] = audit["covered"] == audit["n_certified"] == M * M
    checks["q_envelope_holds_exact_eigenvalue"] = audit["eigen_gate_ok"] == M * M
    checks["F_covered"] = bool(audit["force_ok"])
    checks["centroid_covered"] = bool(audit["centroid_ok"])
    checks["verdict_separated"] = (
        res.downstream is not None and res.downstream.verdict == "SEPARATED"
    )
    band = float(np.max(hi - lo))
    checks["envelope_tight"] = band <= 4.0 * delta_tot
    checks["arc_premise_holds"] = audit["arc_violations"] == 0
    checks["fraction_audit_ok"] = bool(audit["ok"])

    c_iv = res.c_interval()
    metrics = {
        "M": M,
        "nodes": M * M,
        "scheme": scheme,
        "frame_ms": ms,
        "core_ms": res.core_ms,
        "delta_tot": delta_tot,
        "Y12_abs_min": float(np.abs(scn.field.Y12).min()),
        "theta_deg_observed": [float(th.min()), float(th.max())],
        "q_true_range": [float(scn.q_true.min()), float(scn.q_true.max())],
        "lam_branch_gap_min": float(np.min(scn.lam2 - scn.lam1)),
        "C_interval": None if c_iv is None else list(c_iv),
        "C_width": None if c_iv is None else c_iv[1] - c_iv[0],
        "C_components": len(res.c_set),
        "C_true": float(scn.q_true[0]),
        "band_width_max": band,
        "band_width_mean": float(np.mean(hi[ok] - lo[ok])),
        "F_bounds": None
        if res.downstream is None
        else [res.downstream.force.f_lb, res.downstream.force.f_ub],
        "F_true": scn.f_true,
        "centroid_box": None
        if res.downstream is None
        else [
            [res.downstream.centroid.x_lo, res.downstream.centroid.x_hi],
            [res.downstream.centroid.y_lo, res.downstream.centroid.y_hi],
        ],
        "centroid_true": list(scn.centroid_true),
        "J_UB": None if res.downstream is None else res.downstream.j_ub,
        "n_lp_solves": res.diagnostics.get("n_lp_solves", 0),
        "tolerance": res.diagnostics["tolerance"],
        "c2": cal["c2"],
        "c3": cal["c3"],
        "audit": audit,
        "summary": summ,
    }
    return {
        "name": "oblique_nonuniform_bend",
        "ok": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "failures": [k for k, v in checks.items() if not v] + audit["failures"],
    }


# --------------------------------------------------------------------------- 2
def _fit_exponent(xs: Sequence[float], ys: Sequence[float]) -> float:
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    slope, _ = np.linalg.lstsq(A, ly, rcond=None)[0]
    return float(slope)


def benchmark_scaling(
    Ms: Sequence[int] = (4, 8, 12, 16),
    repeats: int = 3,
    seed: int = 7,
    delta_tot: float = 3e-4,
    include_bf: bool = True,
) -> Dict[str, object]:
    rows: List[Dict[str, float]] = []
    for M in Ms:
        scn = make_scenario(M=M, delta_tot=delta_tot, seed=seed)
        cal = calibrate(scn.field)
        times: List[float] = []
        core: List[float] = []
        lp: List[float] = []
        res = None
        for _ in range(repeats):
            res, ms = _solve(scn, c2=cal["c2"], c3=cal["c3"])
            times.append(ms)
            core.append(res.core_ms)
            lp.append(res.timings.get("module4_ms", 0.0))

        row: Dict[str, float] = {
            "M": M,
            "nodes": M * M,
            "frame_ms": float(np.median(times)),
            "core_ms": float(np.median(core)),
            "module1_ms": res.timings.get("module1_ms", 0.0),
            "module2_ms": res.timings.get("module2_ms", 0.0),
            "module3_ms": res.timings.get("module3_ms", 0.0),
            "module4_ms": float(np.median(lp)),
            "status": res.status,
            "c_status": res.c_status,
            "n_components": len(res.c_set),
        }
        if include_bf:
            g = build_edge_graph(scn.field, scn.delta_tot, c2=cal["c2"], c3=cal["c3"])
            arcs = g.arcs()
            t = time.perf_counter()
            bellman_ford(g.n_nodes, arcs, 0, early_exit=False)  # worst case: V-1 sweeps
            row["bf_ms"] = (time.perf_counter() - t) * 1e3
        rows.append(row)

    Mv = [r["M"] for r in rows]
    exp_core = _fit_exponent(Mv, [max(r["core_ms"], 1e-9) for r in rows])
    exp_frame = _fit_exponent(Mv, [max(r["frame_ms"], 1e-9) for r in rows])
    exp_bf = (
        _fit_exponent(Mv, [max(r["bf_ms"], 1e-9) for r in rows]) if include_bf else None
    )

    checks = {
        # the exact+path core stays in the millisecond range over the sweep
        "core_ms_under_120": rows[-1]["core_ms"] < 120.0,
        "monotone_core": all(
            rows[i]["core_ms"] <= rows[i + 1]["core_ms"] * 1.05 for i in range(len(rows) - 1)
        ),
        # No frame may *lie*: every grid must either certify a unique C or
        # honestly report the branch ambiguity.  Coarse grids cannot resolve the
        # ruling-scale heterogeneity, so M=4 legitimately ends ambiguous -- that
        # is the correct answer, not a failure.
        "no_frame_falsified": all(
            r["status"] in ("CERTIFIED", "AMBIGUOUS_BRANCHES") for r in rows
        ),
        "resolved_when_resolved": all(
            r["status"] == "CERTIFIED" for r in rows if r["M"] >= 8
        ),
    }
    if include_bf:
        # worst-case Bellman-Ford is O(V*E) = O(M^4)
        checks["bf_exponent_near_4"] = 3.0 <= float(exp_bf) <= 5.0

    return {
        "name": "scaling_benchmark",
        "ok": all(checks.values()),
        "checks": checks,
        "rows": rows,
        "exponents": {"core": exp_core, "frame": exp_frame, "bellman_ford": exp_bf},
    }


# --------------------------------------------------------------------------- 3
def acceptance_negative_cycle(
    M: int = 10,
    delta_tot: float = 3e-4,
    seed: int = 7,
    amp: float = 2.2,
    rot_deg: float = 60.0,
    center: Tuple[float, float] = (0.86, 0.86),
    radius: float = 0.15,
) -> Dict[str, object]:
    base = make_scenario(M=M, delta_tot=delta_tot, seed=seed)
    # Priors come from the *clean calibration frame*, never from the frame under
    # test: calibrating on the defective frame would let the defect widen its own
    # tolerance and absorb itself -- the model could then never be falsified.
    cal = calibrate(base.field)
    scn = inject_defect(
        base, mode="deviatoric", center=center, radius=radius, amp=amp, rot_deg=rot_deg
    )
    scn_iso = inject_defect(
        base, mode="isotropic", center=center, radius=radius, amp=amp, rot_deg=rot_deg
    )

    res_a, ms_a = _solve(scn, policy="abstain", c2=cal["c2"], c3=cal["c3"])
    res_b, ms_b = _solve(scn, policy="relax", c2=cal["c2"], c3=cal["c3"])
    res_c, _ = _solve(scn_iso, policy="abstain", c2=cal["c2"], c3=cal["c3"])

    audit_a = verify(scn, res_a, check_force=False)
    audit_b = verify(scn, res_b, check_force=False)

    localized = [
        (u // M, u % M) for r in res_a.falsified for u in r.get("abstained_nodes", [])
    ]

    checks: Dict[str, bool] = {}
    checks["abstain_detects_falsification"] = res_a.status == "MODEL_FALSIFIED"
    checks["abstain_has_cycle_record"] = any(
        r.get("mode") == "abstain" and r.get("cycle_edges") for r in res_a.falsified
    )
    checks["abstain_localized_to_corner"] = bool(localized) and all(
        i >= M // 3 and j >= M // 3 for i, j in localized
    )
    checks["abstain_partial_certification"] = 0 < len(res_a.abstained_nodes) < M * M // 2
    checks["abstain_keeps_sound_envelopes"] = bool(audit_a["ok"])
    checks["abstain_no_false_safety"] = (
        res_a.downstream is None or res_a.downstream.verdict != "SEPARATED"
    )

    checks["relax_converges"] = res_b.status == "MODEL_FALSIFIED" and res_b.c_status == "SINGLE_COMPONENT"
    checks["relax_certifies_all"] = len(res_b.abstained_nodes) == 0
    checks["relax_flags_region"] = len(res_b.relaxed_edges) > 0
    checks["relax_keeps_sound_envelopes"] = bool(audit_b["ok"])
    checks["relax_no_false_safety"] = (
        res_b.downstream is None or res_b.downstream.verdict != "SEPARATED"
    )

    checks["control_isotropic_not_falsified"] = res_c.status != "MODEL_FALSIFIED"
    checks["control_no_cycle"] = not any(r.get("cycle_edges") for r in res_c.falsified)

    metrics = {
        "M": M,
        "defect": {"center": center, "radius": radius, "amp": amp, "rot_deg": rot_deg},
        "priors": {"c2": cal["c2"], "c3": cal["c3"], "gap": cal["gap"]},
        "curl_budget": res_a.diagnostics["tolerance"],
        "abstain": {
            "status": res_a.status,
            "n_certified": M * M - len(res_a.abstained_nodes),
            "abstained": sorted(res_a.abstained_nodes),
            "localized": sorted(localized),
            "n_records": len(res_a.falsified),
            "relaxed_edges": 0,
            "verdict": None if res_a.downstream is None else res_a.downstream.verdict,
            "frame_ms": ms_a,
        },
        "relax": {
            "status": res_b.status,
            "c_status": res_b.c_status,
            "C_interval": None if res_b.c_interval() is None else list(res_b.c_interval()),
            "relaxed_edges": len(res_b.relaxed_edges),
            "n_records": len(res_b.falsified),
            "verdict": None if res_b.downstream is None else res_b.downstream.verdict,
            "frame_ms": ms_b,
        },
        "control": {
            "status": res_c.status,
            "n_records": len(res_c.falsified),
            "n_certified": M * M - len(res_c.abstained_nodes),
        },
    }
    return {
        "name": "negative_cycle_degradation",
        "ok": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "failures": [k for k, v in checks.items() if not v] + audit_a["failures"] + audit_b["failures"],
    }


# --------------------------------------------------------------------------- 4
def acceptance_constant_cylinder(
    M: int = 12,
    delta_tot: float = 3e-4,
    q_a: float = 0.42,
    q_b: float = 0.13,
    seed: int = 13,
) -> Dict[str, object]:
    """Constant curvature: both branches constant -> two honest C components."""
    scn = make_cylinder(M=M, delta_tot=delta_tot, q_a=q_a, q_b=q_b, seed=seed)
    cal = calibrate(scn.field)
    res, ms = _solve(scn, kernel=None, c2=cal["c2"], c3=cal["c3"])
    audit = verify(scn, res, check_force=False, check_arcs=True)

    comps = res.c_components()
    lo_comp, hi_comp = (comps[0], comps[-1]) if len(comps) >= 2 else ((np.nan,) * 2, (np.nan,) * 2)
    contains_a = any(lo <= q_a <= hi for lo, hi in comps)
    contains_b = any(lo <= q_b <= hi for lo, hi in comps)
    sep = (hi_comp[0] - lo_comp[1]) if len(comps) >= 2 else float("nan")

    checks: Dict[str, bool] = {}
    checks["status_ambiguous"] = res.status == "AMBIGUOUS_BRANCHES"
    checks["c_status_ambiguous"] = res.c_status == "AMBIGUOUS_BRANCHES"
    checks["two_components"] = len(comps) == 2
    checks["component_contains_qA"] = bool(contains_a)
    checks["component_contains_qB"] = bool(contains_b)
    checks["components_separated"] = bool(len(comps) == 2 and sep > 0.0)
    checks["no_false_single_component"] = res.c_interval() is None
    checks["envelopes_tight"] = all((hi - lo) <= 4.0 * delta_tot for lo, hi in comps)
    checks["fraction_audit_ok"] = bool(audit["ok"])
    checks["no_abstentions"] = len(res.abstained_nodes) == 0

    metrics = {
        "M": M,
        "delta_tot": delta_tot,
        "q_A": q_a,
        "q_B": q_b,
        "frame_ms": ms,
        "components": [list(c) for c in comps],
        "component_widths": [hi - lo for lo, hi in comps],
        "separation": sep,
        "branch_gap": q_a - q_b,
        "eigenvalues": [float(scn.lam1.flat[0]), float(scn.lam2.flat[0])],
        "Y12": float(scn.field.Y12.flat[0]),
        "audit": audit,
    }
    return {
        "name": "constant_cylinder_ambiguity",
        "ok": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "failures": [k for k, v in checks.items() if not v] + audit["failures"],
    }


# --------------------------------------------------------------------------- 5
def compare_schemes(
    M: int = 12,
    delta_tot: float = 3e-4,
    seed: int = 7,
) -> Dict[str, object]:
    """Scheme A (first order, ``C^2``) vs scheme B (trapezoid interior, ``C^3``)."""
    scn = make_scenario(M=M, delta_tot=delta_tot, seed=seed)
    cal = calibrate(scn.field)
    out: Dict[str, Dict[str, object]] = {}

    for scheme in ("A", "B"):
        res, ms = _solve(scn, scheme=scheme, c2=cal["c2"], c3=cal["c3"])
        lo, hi, ok = res.q_arrays
        stats = _scheme_stats(scn.field, scn.q_true, delta_tot, scheme, cal["c2"], cal["c3"])
        c_iv = res.c_interval()
        out[scheme] = {
            "status": res.status,
            "c_status": res.c_status,
            "C_interval": c_iv,
            "C_width": None if c_iv is None else c_iv[1] - c_iv[0],
            "band_width_max": float(np.max(hi - lo)),
            "core_ms": res.core_ms,
            "frame_ms": ms,
            "audit_ok": bool(verify(scn, res)["ok"]),
            **stats,
        }

    A, B = out["A"], out["B"]
    checks = {
        "both_certified": A["status"] == B["status"] == "CERTIFIED",
        "both_single_component": A["c_status"] == B["c_status"] == "SINGLE_COMPONENT",
        "both_audit_ok": bool(A["audit_ok"]) and bool(B["audit_ok"]),
        # each scheme's budget must dominate its own drift residual (soundness
        # of the premise the envelope is built on)
        "A_budget_sound": bool(A["slack_min"] > 0.0),
        "B_budget_sound": bool(B["slack_min"] > 0.0),
        # B is the tighter *budget* (that is what the C^3 claim buys)
        "B_budget_tighter": B["w_mean"] < A["w_mean"],
        # the C interval is pinned by the root's own data interval, so both
        # schemes must report exactly the same width -- an invariant, not a bug
        "C_width_same": abs(A["C_width"] - B["C_width"]) <= 1e-12,
    }
    return {
        "name": "scheme_A_vs_B",
        "ok": all(checks.values()),
        "checks": checks,
        "M": M,
        "rows": out,
        "ratio": {
            "w_mean_A_over_B": A["w_mean"] / B["w_mean"],
            "resid_A_over_B": A["resid_max"] / max(B["resid_max"], 1e-300),
            "core_ms_A_over_B": A["core_ms"] / max(B["core_ms"], 1e-300),
        },
        "failures": [k for k, v in checks.items() if not v],
    }
