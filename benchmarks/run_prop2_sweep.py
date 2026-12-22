"""Proposition 2 closed-loop: naive isometric budget vs the non-isometry budget.

Same 42 points of the regime-C phase sweep (``6 x eps_stretch`` by
``7 x K_max``), same specimen, same kernel, same downstream LP, same truth --
only the *budget* changes:

``naive``   ``delta = delta_iso``, calibrated on the ``eps = 0`` nominal frame.
            This is the arm that produced the 159x confident false positive
            (``F_LB = 1.72e-3`` against ``F_true = 1.08e-5``, status
            ``CERTIFIED``, ``c_status = SINGLE_COMPONENT``, verdict ``SEPARATED``).
``prop2``   the T-line Proposition 2 budget

                delta_noniso = delta_iso + eps + |zeta| sqrt(K_max) (1 + 2 eps)

            plus the discrete remainder :func:`gcglobal.codazzi.noniso_edge_budget`
            on every edge (the connection/Christoffel part).

Why the naive arm fails *silently* rather than loudly: a **uniform** in-plane
prestrain has ``dg = 0``, so its Codazzi circulation is identically zero -- the
curl cannot see it, no matter how tight the budget.  The non-isometry therefore
never reaches the negative-cycle test; it reaches the *enclosure*, where a
radius calibrated at ``eps = 0`` is simply too small.  Proposition 2 fixes the
radius, not the curl, and that is exactly what the comparison measures.

Run: ``python -m benchmarks.run_prop2_sweep``
"""

from __future__ import annotations

import csv
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from benchmarks.fem_generator import (
    REGIMES,
    _geometry,
    _press_field,
    _spec,
    _target_scale,
    calibrate,
)
from benchmarks.shell_fem import ShellSpec
from gcglobal import GCSolver, SolveOptions
from gcglobal.codazzi import noniso_edge_budget
from gcglobal.tensors import TensorField

HERE = os.path.dirname(os.path.abspath(__file__))
R_SAFE = 1.25
EPS_GRID = (0.0, 0.002, 0.005, 0.01, 0.02, 0.04)
K_GRID = (-20.0, -12.0, -6.0, 0.0, 6.0, 12.0, 20.0)
TARGET_W_OVER_T = 0.30


def calibrate_isometric(key: str = "C"):
    """Calibration of the *isometric* baseline: ``eps_stretch = 0`` nominal frame.

    Regime C's spec carries ``eps_stretch = 0.006``, so its own calibration is
    already slightly non-isometric.  The naive arm has to be the clean baseline
    (``eps = 0``) -- otherwise it would be smuggling part of the fix into the
    control.  The regime table is patched for the duration of the call and
    restored even on failure.
    """
    saved = REGIMES[key]["eps_stretch"]
    REGIMES[key]["eps_stretch"] = 0.0
    try:
        cal = calibrate(key)
    finally:
        REGIMES[key]["eps_stretch"] = saved
    return cal


def prop2_budget(delta_iso: float, eps: float, k_max: float, zeta: float) -> float:
    """``delta_noniso = delta_tot + eps + |zeta| sqrt(K_max) (1 + 2 eps)``."""
    return float(delta_iso) + float(eps) + abs(float(zeta)) * np.sqrt(abs(float(k_max))) * (
        1.0 + 2.0 * float(eps)
    )


def _arm(
    field: TensorField,
    delta: float,
    cal,
    xy: Tuple[np.ndarray, np.ndarray],
    w_extra,
    scheme: str = "A",
) -> Dict[str, object]:
    from gcglobal.downstream import DownstreamResult  # noqa: F401  (typing only)

    t0 = time.perf_counter()
    res = GCSolver(
        field,
        SolveOptions(
            delta_tot=float(delta),
            kernel=cal.G0,
            coordinates=xy,
            c2=cal.c2,
            c3=cal.c3,
            scheme=scheme,
            policy="abstain",
            r_safe=R_SAFE,
            extra_edge_w=w_extra,
        ),
    ).solve()
    dt = (time.perf_counter() - t0) * 1e3
    d = res.downstream
    has = d is not None and d.force.f_lb is not None and d.force.f_ub is not None
    return {
        "delta": float(delta),
        "status": res.status,
        "c_status": res.c_status,
        "n_certified": int(sum(1 for c in res.node_certs if c.status == "CERTIFIED")),
        "C_width": None if res.c_interval() is None else float(res.c_interval()[1] - res.c_interval()[0]),
        "has_bounds": bool(has),
        "F_LB": None if not has else float(d.force.f_lb),
        "F_UB": None if not has else float(d.force.f_ub),
        "verdict": None if d is None else d.verdict,
        "J_UB": None if d is None else float(d.j_ub),
        "core_ms": res.core_ms,
        "frame_ms": dt,
        "w_mean": float(res.diagnostics.get("tolerance", {}).get("mean_w", np.nan)),
        "gate_ok": bool(res.diagnostics.get("gate", {}).get("ok", False)),
    }


def run(eps_grid: Sequence[float] = EPS_GRID, k_grid: Sequence[float] = K_GRID) -> List[Dict[str, object]]:
    cal = calibrate_isometric("C")
    spec_c = _spec("C")
    M = 8
    shell = ShellSpec(M=M + 2, M_obs=M)
    g = np.arange(shell.M) * shell.h
    Xf, Yf = np.meshgrid(g, g, indexing="xy")
    xy = _geometry(spec_c)[0]  # only for the shape; xy comes from the probe below
    from benchmarks.shell_fem import ShellFEM

    probe = ShellFEM(shell, np.zeros_like(Xf), np.zeros_like(Xf), np.zeros_like(Xf))
    xy = probe.obs_xy
    p_unit = _press_field([(0.5, 0.5, 1.0, 0.10)], xy)
    p_unit /= p_unit.max()

    rows: List[Dict[str, object]] = []
    for eps in eps_grid:
        for kk in k_grid:
            local = ShellSpec(M=shell.M, M_obs=M, eps_stretch=float(eps))
            amp = abs(float(kk))
            sign = 1.0 if kk >= 0 else -1.0
            b0 = (amp * np.ones_like(Xf), np.zeros_like(Xf), sign * amp * np.ones_like(Xf))
            target_w = TARGET_W_OVER_T * shell.thickness
            p_scale, _w = _target_scale(spec_c, local, b0, [(0.5, 0.5, 1.0, 0.10)], target_w)
            p = p_unit * p_scale
            fem = ShellFEM(local, *b0)
            sol = fem.solve(p)
            Yd = fem.tensor_increment(sol)
            q_clean = fem.observe(sol)
            resid = float(np.abs(q_clean.reshape(-1) - cal.G0 @ p).max())
            F_true = float(p.sum())

            d_naive = float(cal.delta_tot)
            d_prop = prop2_budget(d_naive, eps, kk, shell.zeta)
            dw = noniso_edge_budget(
                TensorField(Yd[..., 0], Yd[..., 1], Yd[..., 2], delta_tot=d_prop, h=shell.h),
                eps_stretch=eps,
                kappa_max=kk,
                zeta=shell.zeta,
            )

            field_n = TensorField(Yd[..., 0], Yd[..., 1], Yd[..., 2], delta_tot=d_naive, h=shell.h)
            field_p = TensorField(Yd[..., 0], Yd[..., 1], Yd[..., 2], delta_tot=d_prop, h=shell.h)
            a = _arm(field_n, d_naive, cal, xy, None)
            b = _arm(field_p, d_prop, cal, xy, dw)

            row: Dict[str, object] = {
                "eps_stretch": float(eps),
                "K_max": float(kk),
                "region": float(kk * kk) * sign,
                "w_over_t": float(np.abs(sol.dof(2)).max() / shell.thickness),
                "model_residual": resid,
                "F_true": F_true,
                "w_extra_mean": float(np.mean(dw)),
            }
            for tag, arm in (("naive", a), ("prop2", b)):
                covered = None
                if arm["has_bounds"]:
                    covered = bool(
                        arm["F_LB"] - 1e-30 <= F_true <= arm["F_UB"] * (1 + 1e-12)
                    )
                row[f"{tag}_delta"] = arm["delta"]
                row[f"{tag}_resid_over_delta"] = resid / max(arm["delta"], 1e-300)
                row[f"{tag}_status"] = arm["status"]
                row[f"{tag}_c_status"] = arm["c_status"]
                row[f"{tag}_n_certified"] = arm["n_certified"]
                row[f"{tag}_C_width"] = arm["C_width"]
                row[f"{tag}_F_LB"] = arm["F_LB"]
                row[f"{tag}_F_UB"] = arm["F_UB"]
                row[f"{tag}_verdict"] = arm["verdict"]
                row[f"{tag}_covered"] = covered
                row[f"{tag}_false_safe"] = bool(arm["has_bounds"] and covered is False)
                row[f"{tag}_no_bounds"] = not arm["has_bounds"]
                row[f"{tag}_w_mean"] = arm["w_mean"]
                row[f"{tag}_core_ms"] = arm["core_ms"]
                row[f"{tag}_frame_ms"] = arm["frame_ms"]
                row[f"{tag}_gate_ok"] = arm["gate_ok"]
            rows.append(row)
    return rows


def summarize(rows: List[Dict[str, object]], tag: str) -> Dict[str, object]:
    n = len(rows)
    bounds = [r for r in rows if not r[f"{tag}_no_bounds"]]
    covered = [r for r in bounds if r[f"{tag}_covered"]]
    false_safe = [r for r in rows if r[f"{tag}_false_safe"]]
    verdicts: Dict[str, int] = {}
    for r in rows:
        key = str(r[f"{tag}_verdict"])
        verdicts[key] = verdicts.get(key, 0) + 1
    sep = [r for r in rows if r[f"{tag}_verdict"] == "SEPARATED"]
    rs = [float(r[f"{tag}_resid_over_delta"]) for r in rows]
    return {
        "arm": tag,
        "n": n,
        "n_bounds": len(bounds),
        "n_no_bounds": n - len(bounds),
        "n_covered": len(covered),
        "coverage": (len(covered) / len(bounds)) if bounds else None,
        "false_safe": len(false_safe),
        "n_separated": len(sep),
        "verdicts": verdicts,
        "resid_over_delta_med": float(np.median(rs)),
        "resid_over_delta_max": float(np.max(rs)),
        "C_width_med": float(np.median([r[f"{tag}_C_width"] for r in rows
                                        if r[f"{tag}_C_width"] is not None]))
        if any(r[f"{tag}_C_width"] is not None for r in rows) else None,
    }


FIELDS = [
    "eps_stretch", "K_max", "region", "w_over_t", "model_residual", "F_true",
    "w_extra_mean",
    "naive_delta", "naive_resid_over_delta", "naive_status", "naive_c_status",
    "naive_n_certified", "naive_C_width", "naive_F_LB", "naive_F_UB",
    "naive_verdict", "naive_covered", "naive_false_safe", "naive_no_bounds",
    "naive_w_mean", "naive_core_ms", "naive_frame_ms", "naive_gate_ok",
    "prop2_delta", "prop2_resid_over_delta", "prop2_status", "prop2_c_status",
    "prop2_n_certified", "prop2_C_width", "prop2_F_LB", "prop2_F_UB",
    "prop2_verdict", "prop2_covered", "prop2_false_safe", "prop2_no_bounds",
    "prop2_w_mean", "prop2_core_ms", "prop2_frame_ms", "prop2_gate_ok",
]


def main() -> None:
    rows = run()
    _write(os.path.join(HERE, "noniso_prop2_comparison.csv"), rows, FIELDS)

    print("\n=== Proposition 2: naive isometric budget vs non-isometry budget ===")
    print(f"{'arm':7s}{'pts':>4s}{'bounds':>7s}{'none':>5s}{'cov':>7s}"
          f"{'F-SAFE':>7s}{'SEP':>5s}{'resid/d med':>12s}{'max':>8s}")
    for tag in ("naive", "prop2"):
        s = summarize(rows, tag)
        cov = "  NA  " if s["coverage"] is None else f"{s['coverage']:.3f}"
        print(f"{tag:7s}{s['n']:4d}{s['n_bounds']:7d}{s['n_no_bounds']:5d}{cov:>7s}"
              f"{s['false_safe']:7d}{s['n_separated']:5d}"
              f"{s['resid_over_delta_med']:12.2f}{s['resid_over_delta_max']:8.2f}")
        print(f"        verdicts={s['verdicts']}")

    print("\nper-point table (naive -> prop2):")
    print(f"{'eps':>6s}{'K':>7s}{'resid/d N':>10s}{'resid/d P':>10s}"
          f"{'verdict N':>16s}{'verdict P':>16s}{'F-SAFE':>8s}")
    for r in rows:
        fs = "YES" if r["naive_false_safe"] else ("prop2" if r["prop2_false_safe"] else "-")
        print(f"{r['eps_stretch']:6.3f}{r['K_max']:+7.1f}"
              f"{r['naive_resid_over_delta']:10.2f}{r['prop2_resid_over_delta']:10.2f}"
              f"{str(r['naive_verdict']):>16s}{str(r['prop2_verdict']):>16s}{fs:>8s}")


def _write(path: str, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("wrote", path)


if __name__ == "__main__":
    main()
