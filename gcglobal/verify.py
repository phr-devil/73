"""Independent verification of a :class:`SolveResult`.

This module deliberately re-derives everything it can from the raw scenario
(no reuse of the solver's intermediate intervals):

* every certified node's truth value must sit inside the reported envelope;
* every reported envelope must contain an *exact* eigenvalue of the rational
  observation matrix -- checked with :func:`has_eigenvalue_in_interval`, i.e.
  pure rational arithmetic, no floating point;
* the truth amplitude at the root must sit inside the reported ``C_global``;
* the truth must satisfy every Codazzi arc it is supposed to satisfy (a direct
  test of the premise that produced the envelope);
* force and centroid truths must sit inside the certified boxes.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional

from .codazzi import build_edge_graph
from .exact import has_eigenvalue_in_interval
from .intervals import point_in
from .solver import SolveResult
from .synthetic import Scenario

__all__ = ["verify"]


def verify(
    scn: Scenario,
    result: SolveResult,
    check_force: bool = True,
    check_arcs: bool = True,
) -> Dict[str, object]:
    M = result.M
    q_true = scn.q_true
    field = scn.field

    failures: List[str] = []
    n_cert = 0
    covered = 0
    eigen_ok = 0
    max_excess = 0.0

    for cert in result.node_certs:
        if cert.q_lb is None or cert.q_ub is None:
            continue
        n_cert += 1
        u = cert.index
        qt = Fraction(float(q_true[u]))
        if cert.q_lb <= qt <= cert.q_ub:
            covered += 1
        else:
            excess = float(
                (qt - cert.q_ub) if qt > cert.q_ub else (cert.q_lb - qt)
            )
            max_excess = max(max_excess, excess)
            failures.append(f"node {u}: truth {float(qt):.6g} outside [{float(cert.q_lb):.6g},{float(cert.q_ub):.6g}]")

        a, b, d = field.rational_node(u)
        if has_eigenvalue_in_interval(a, b, d, cert.q_lb, cert.q_ub):
            eigen_ok += 1
        else:
            failures.append(f"node {u}: envelope holds no exact eigenvalue")

    # ------------------------------------------------------------- C coverage
    c_true = Fraction(float(q_true[0]))
    c_ok = True
    if result.c_status in ("SINGLE_COMPONENT", "AMBIGUOUS_BRANCHES"):
        c_ok = point_in(result.c_set, c_true)
        if not c_ok:
            failures.append(f"root truth {float(c_true):.6g} outside C_global")

    # ------------------------------------------------------------ arc premise
    arc_viol = 0
    if check_arcs:
        g = build_edge_graph(
            field,
            scn.delta_tot,
            scheme=str(result.diagnostics.get("scheme", "A")),
            c2=float(result.diagnostics.get("c2", 1.0)),
            c3=float(result.diagnostics.get("c3", 1.0)),
            zeta_floor=float(result.diagnostics.get("zeta_floor", 0.5)),
        )
        for e in range(g.n_edges):
            u, v = int(g.eu[e]), int(g.ev[e])
            d = float(g.drift[e])
            w = float(g.w[e])
            if float(q_true[v]) - float(q_true[u]) > d + w * (1 + 1e-9):
                arc_viol += 1

    # --------------------------------------------------------------- force
    f_ok: Optional[bool] = None
    cent_ok: Optional[bool] = None
    if check_force and result.downstream is not None and result.downstream.force.status == "CERTIFIED":
        d = result.downstream
        f_ok = (d.force.f_lb - 1e-9) <= scn.f_true <= (d.force.f_ub + 1e-9)
        if not f_ok:
            failures.append(f"F truth {scn.f_true:.6g} outside [{d.force.f_lb:.6g},{d.force.f_ub:.6g}]")
        if d.centroid.status == "CERTIFIED":
            cx, cy = scn.centroid_true
            cent_ok = (
                d.centroid.x_lo - 1e-9 <= cx <= d.centroid.x_hi + 1e-9
                and d.centroid.y_lo - 1e-9 <= cy <= d.centroid.y_hi + 1e-9
            )
            if not cent_ok:
                failures.append(
                    f"centroid truth ({cx:.6g},{cy:.6g}) outside box "
                    f"[{d.centroid.x_lo:.6g},{d.centroid.x_hi:.6g}]x"
                    f"[{d.centroid.y_lo:.6g},{d.centroid.y_hi:.6g}]"
                )

    # ------------------------------------------------- no false safety claim
    false_safety = False
    if result.status == "CERTIFIED" and result.downstream is not None:
        if result.downstream.verdict == "SEPARATED" and result.abstained_nodes:
            false_safety = True
            failures.append("SEPARATED claimed while nodes are abstained")

    gate = field.gate
    ok = (
        not failures
        and gate.ok
        and (n_cert == 0 or covered == n_cert)
        and (n_cert == 0 or eigen_ok == n_cert)
        and c_ok
        and not false_safety
    )

    return {
        "ok": ok,
        "n_certified": n_cert,
        "n_nodes": M * M,
        "covered": covered,
        "eigen_gate_ok": eigen_ok,
        "max_excess": max_excess,
        "c_ok": c_ok,
        "c_true": float(c_true),
        "arc_violations": arc_viol,
        "force_ok": f_ok,
        "centroid_ok": cent_ok,
        "false_safety": false_safety,
        "failures": failures,
        "gate": gate.summary(),
    }


def summarize(result: SolveResult) -> Dict[str, object]:
    lo, hi, ok = result.q_arrays
    widths = (hi - lo)[ok]
    return {
        "status": result.status,
        "c_status": result.c_status,
        "c_set": result.c_interval(),
        "n_span": (
            (float(result.c_set[-1][1]) - float(result.c_set[0][0])) if result.c_set else 0.0
        ),
        "n_components": len(result.c_set),
        "n_certified": int(ok.sum()),
        "n_abstained": int((~ok).sum()),
        "band_width_mean": float(widths.mean()) if widths.size else 0.0,
        "band_width_max": float(widths.max()) if widths.size else 0.0,
        "downstream": None if result.downstream is None else result.downstream.as_dict(),
        "n_falsified_records": len(result.falsified),
        "relaxed_edges": len(result.relaxed_edges),
    }
