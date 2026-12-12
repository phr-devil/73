"""Pilot: GC-Global behaviour on the real FEM samples (temp script)."""
from __future__ import annotations

import numpy as np

from benchmarks.fem_generator import calibrate, generate_samples
from gcglobal import GCSolver, SolveOptions
from gcglobal.tensors import TensorField


def run(regime: str, n_probe: int = 6) -> None:
    cal = calibrate(regime)
    samples, cal = generate_samples(regime, cal)
    xy = cal.xy
    M = samples[0].Y11.shape[0]
    print(f"=== {regime}  delta={cal.delta_tot:.3e}  qmax={samples[0].meta['q_clean_max']:.3e} "
          f"delta/qmax={cal.meta['delta_over_qmax']:.2f}")
    for k in range(n_probe):
        smp = samples[k]
        f = TensorField(smp.Y11, smp.Y12, smp.Y22, delta_tot=cal.delta_tot, h=1.0 / (M - 1))
        r = GCSolver(
            f,
            SolveOptions(delta_tot=cal.delta_tot, kernel=cal.G0, coordinates=xy,
                         c2=cal.c2, c3=cal.c3, policy="abstain", r_safe=1.25),
        ).solve()
        gt = r.diagnostics.get("gate", {})
        print(f"  {k:2d} {r.status:12s} c={r.c_status:10s} comps={len(r.c_set)} "
              f"cert={sum(1 for c in r.node_certs if c.status=='CERTIFIED'):2d}/{len(r.node_certs):2d} "
              f"gate_ok={gt.get('ok')} merged_fail={gt.get('merged_gate_failed')} "
              f"resid/d={smp.meta['model_residual_over_delta']:.2f} ms={r.core_ms:.0f}")
        if r.downstream is not None:
            d = r.downstream
            lb, ub = d.force.f_lb, d.force.f_ub
            print(f"      force={d.force.status} F=[{lb},{ub}] true={smp.F_true:.3e} "
                  f"ratio={None if ub is None else ub / smp.F_true:.2f} "
                  f"covered={None if ub is None else lb <= smp.F_true <= ub} "
                  f"verdict={d.verdict} cen={d.centroid.status}")
        else:
            print("      downstream: None")


if __name__ == "__main__":
    for key in ("A", "B", "C"):
        run(key)
        print()
