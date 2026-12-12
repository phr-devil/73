"""Diagnose GATE_FAILED on real FEM observations (temporary script)."""
from __future__ import annotations

import numpy as np

from benchmarks.fem_generator import calibrate, generate_samples
from gcglobal.tensors import TensorField
from gcglobal.exact import eigen_bounds, has_eigenvalue_in_interval, merged_branch_gate, rat_down, rat_up
from fractions import Fraction


def diag(regime: str) -> None:
    cal = calibrate(regime)
    samples, cal = generate_samples(regime, cal)
    smp = samples[0]
    f = TensorField(smp.Y11, smp.Y12, smp.Y22, delta_tot=cal.delta_tot)
    g = f.gate
    print(f"=== {regime}  delta={cal.delta_tot:.3e}  qmax={smp.meta['q_noisy_max']:.3e}")
    print("   ", g.summary())

    lam = f.eigenvalues()
    neg1 = int((lam[..., 0] < 0).sum())
    print(f"    lam1<0 nodes: {neg1}/{f.n_nodes}   lam1 range [{lam[...,0].min():.3e}, {lam[...,0].max():.3e}]")
    print(f"    lam2 range [{lam[...,1].min():.3e}, {lam[...,1].max():.3e}]")

    # classify failures
    from gcglobal.exact import ulp_pad_2x2
    d = Fraction(cal.delta_tot)
    kinds = {"clamped_left": 0, "plain": 0, "merged": 0}
    for (idx, k) in g.failures:
        i, j = divmod(idx, f.M)
        a = Fraction(float(f.Y11[i, j])); b = Fraction(float(f.Y12[i, j])); dd = Fraction(float(f.Y22[i, j]))
        if k == -1:
            kinds["merged"] += 1
            continue
        pad = ulp_pad_2x2(a, b, dd)
        lo_k, hi_k = eigen_bounds(a, b, dd)[k]
        lo = rat_down(lo_k, d + pad); hi = rat_up(hi_k, d + pad)
        if hi < 0:
            kinds["clamped_left"] += 1
        elif lo < 0:
            kinds["clamped_left"] += 1
        else:
            kinds["plain"] += 1
    print("    failure kinds:", kinds, "n_failures:", len(g.failures))

    # hypothesis: failures are exactly the nodes whose RAW bracket straddles 0
    # with the branch root negative; test on all nodes
    bad_raw = 0
    bad_clamped = 0
    for i in range(f.M):
        for j in range(f.M):
            a = Fraction(float(f.Y11[i, j])); b = Fraction(float(f.Y12[i, j])); dd = Fraction(float(f.Y22[i, j]))
            pad = ulp_pad_2x2(a, b, dd)
            for k, (lo_k, hi_k) in enumerate(eigen_bounds(a, b, dd)):
                lo = rat_down(lo_k, d + pad); hi = rat_up(hi_k, d + pad)
                if hi < 0:
                    continue
                ok_raw = has_eigenvalue_in_interval(a, b, dd, lo, hi)
                lo_c = lo if lo > 0 else Fraction(0)
                ok_cl = has_eigenvalue_in_interval(a, b, dd, lo_c, hi)
                if not ok_raw:
                    bad_raw += 1
                if not ok_cl:
                    bad_clamped += 1
    print(f"    raw-bracket gate failures: {bad_raw}   clamped-bracket gate failures: {bad_clamped}")
    print(f"    ratio bad_clamped/n_nodes = {bad_clamped}/{f.n_nodes}")


if __name__ == "__main__":
    for key in ("A", "B", "C"):
        diag(key)
        print()
