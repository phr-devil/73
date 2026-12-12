"""Diagnose the 26.7 % truth-misses of ``benchmarks/gauge_ablation.py`` (regime A).

Three questions, answered per sample, in the order the pipeline asks them:

1. **Upstream** -- does the node box ``[q_lb, q_ub]`` contain the true linear
   reading ``q_true``?  In ``gauge_ablation.py`` the box is built as
   ``q_true +- delta``, so this check is *trivially* 1.0 and it is reported here
   only to rule the upstream stage out.  The non-trivial version of the same
   question is: does the **model** reproduce the reading at the true load, i.e.
   is ``|G p_true - q_true| <= delta`` at every node?  That is the enclosure
   condition, and it is the one that actually fails.
2. **Downstream** -- which side is the miss on: ``F_LB > F_true`` (the point
   model under-predicts the reading, so the LP inflates ``p``) or
   ``F_UB < F_true``?
3. **Cause** -- is the miss explained by a single calibrated ``G0`` failing to
   enclose the nonlinear/rectification error?  Operationally: ``p_true`` is
   feasible for the box LP iff ``max_k (|r_k| - delta) <= 0`` with
   ``r = G p_true - q_true``.  If the infeasible samples are exactly the missed
   ones, the miss is a model-enclosure failure and no amount of LP care fixes
   it -- only a wider/enveloped kernel does.

Run: ``python -m benchmarks.diagnostics._diag_gauge_miss``
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List

import numpy as np

from benchmarks.fem_generator import _geometry, _spec, calibrate, generate_samples
from benchmarks.gauge_ablation import _m0, _read, calibrate_gauge
from benchmarks.shell_fem import ShellFEM
from gcglobal.downstream import certify

HERE = os.path.dirname(os.path.abspath(__file__))


def diagnose(key: str = "A") -> List[Dict[str, object]]:
    cg = calibrate_gauge(key)
    cal = calibrate(key)
    samples, _ = generate_samples(key, cal)
    test = [s for s in samples if s.split == "test"]
    G, delta, m0, xy = cg["G"], cg["delta"], cg["m0"], cg["xy"]
    shell = _geometry(_spec(key))[0]

    rows: List[Dict[str, object]] = []
    for idx, smp in enumerate(test):
        fem = ShellFEM(shell, *smp.b0)
        sol = fem.solve(smp.p_true)
        q_true = _read(fem.tensor_increment(sol, diffuse=True, linear=False), m0)
        p = smp.p_true

        r = G @ p - q_true                              # kernel error at the true load
        viol = float(np.max(np.abs(r) - delta))         # > 0  =>  p_true outside the box
        n_bad = int(np.sum(np.abs(r) > delta))

        lo, hi = q_true - delta, q_true + delta
        up_cov = bool(np.all(q_true >= lo) and np.all(q_true <= hi))

        d = certify(G, lo, hi, xy[0], xy[1], 1.25)
        F = float(p.sum())
        if d.force.f_lb is None:
            side = "NO_BOUNDS"
            covered = None
        else:
            covered = bool(d.force.f_lb - 1e-30 <= F <= d.force.f_ub * (1 + 1e-12))
            if covered:
                side = "OK"
            elif d.force.f_lb > F:
                side = "F_LB>F_true"
            else:
                side = "F_UB<F_true"

        rows.append(
            {
                "sample_index": idx,
                "adversarial": smp.adversarial,
                "F_true": F,
                "F_lb": d.force.f_lb,
                "F_ub": d.force.f_ub,
                "covered": covered,
                "miss_side": side,
                "upstream_box_covers_truth": up_cov,
                "max_abs_kernel_residual": float(np.max(np.abs(r))),
                "delta": delta,
                "residual_over_delta": float(np.max(np.abs(r)) / delta),
                "n_nodes_outside_box": n_bad,
                "p_true_feasible": bool(viol <= 0.0),
                "worst_violation": viol,
                "verdict": d.verdict,
            }
        )
    return rows


def report(rows: List[Dict[str, object]]) -> None:
    miss = [r for r in rows if r["covered"] is False]
    fea = [r for r in rows if r["p_true_feasible"]]
    print(f"n = {len(rows)}   misses = {len(miss)} ({100.0 * len(miss) / max(len(rows), 1):.1f} %)")
    print(f"upstream box covers truth: {sum(1 for r in rows if r['upstream_box_covers_truth'])}/{len(rows)}"
          "  (trivially 1.0 -- the box is centred on the truth)")
    print(f"p_true feasible for the box LP: {len(fea)}/{len(rows)}")
    print(f"   of the misses, p_true infeasible: {sum(1 for r in miss if not r['p_true_feasible'])}/{len(miss)}")
    sides: Dict[str, int] = {}
    for r in rows:
        sides[str(r["miss_side"])] = sides.get(str(r["miss_side"]), 0) + 1
    print(f"miss sides: {sides}")
    if miss:
        rd = [float(r["residual_over_delta"]) for r in miss]
        nb = [int(r["n_nodes_outside_box"]) for r in miss]
        print(f"   misses: resid/delta median {np.median(rd):.2f} (max {np.max(rd):.2f}); "
              f"nodes outside box median {int(np.median(nb))} of 64")
    ok = [r for r in rows if r["p_true_feasible"]]
    if ok:
        print(f"   feasible samples: resid/delta max {max(float(r['residual_over_delta']) for r in ok):.2f}")


if __name__ == "__main__":
    all_rows = diagnose("A")
    report(all_rows)
    path = os.path.join(HERE, "_diag_gauge_miss.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print("wrote", path)
