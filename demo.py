#!/usr/bin/env python
"""Minimal API walk-through: certify one frame of a 2x2 tensor field.

    python demo.py

Three blocks, in increasing order of "what the solver refuses":

1. a Codazzi-consistent oblique frame  -> ``CERTIFIED`` / ``SINGLE_COMPONENT`` C;
2. a constant-curvature cylinder       -> ``AMBIGUOUS_BRANCHES`` (two honest
   components, no guess);
3. how to plug in *your own* observations, and what a non-integrable frame
   looks like from the outside.

To use real data, replace ``Y11/Y12/Y22`` with your measured components, supply
the error radius ``delta_tot``, the ``M^2 x M^2`` non-negative propagation
kernel ``G0`` and the node coordinates.  Nothing else is required -- there is no
branch label, no reference axis and no alignment flag to set.
"""

from __future__ import annotations

import numpy as np

from gcglobal import (
    GCSolver,
    SolveOptions,
    TensorField,
    calibrate,
    make_cylinder,
    make_scenario,
    verify,
)

DELTA = 3e-4


def _print_certificate(res, label: str) -> None:
    lo, hi, ok = res.q_arrays
    print("  status        %s | C: %s" % (res.status, res.c_status))
    if res.c_interval() is not None:
        c = res.c_interval()
        print("  C_global      [%.9f, %.9f]  width %.2e" % (c[0], c[1], c[1] - c[0]))
    else:
        print("  C_global      %d disconnected components: %s"
              % (len(res.c_set), [tuple(round(v, 6) for v in iv) for iv in res.c_components()]))
    print("  certified     %d/%d nodes, max band %.2e"
          % (ok.sum(), ok.size, float(np.max(hi[ok] - lo[ok])) if ok.any() else 0.0))
    if res.downstream is not None and res.downstream.force.status == "CERTIFIED":
        d = res.downstream
        print("  force F       [%.4f, %.4f]" % (d.force.f_lb, d.force.f_ub))
        print("  centroid      x [%.4f, %.4f]  y [%.4f, %.4f]"
              % (d.centroid.x_lo, d.centroid.x_hi, d.centroid.y_lo, d.centroid.y_hi))
        print("  verdict       %s  (J_UB = %+.4f)" % (d.verdict, d.j_ub))
    if res.falsified:
        print("  falsified     %d record(s); abstained nodes %d"
              % (len(res.falsified), len(res.abstained_nodes)))
    print("  timings       %.1f ms frame / %.1f ms core (modules 1-3)"
          % (res.diagnostics["total_ms"], res.core_ms))
    print("  gate          %s" % (res.diagnostics["gate"],))
    print("  (%s)" % label)


def main() -> None:
    # ---- 1. Codazzi-consistent oblique frame: q lands on ONE branch only
    print("\n[1] oblique non-uniform bend, M=12, 37 deg, Y12 != 0")
    scn = make_scenario(M=12, delta_tot=DELTA, seed=7)
    cal = calibrate(scn.field)          # a-priori C^2 / C^3 moduli, clean frame
    res = GCSolver(
        scn.field,
        SolveOptions(
            delta_tot=DELTA,
            kernel=scn.G0,
            coordinates=(scn.X, scn.Y),
            c2=cal["c2"],
            c3=cal["c3"],
            scheme="A",
            policy="abstain",
            r_safe=1.25,
        ),
    ).solve()
    _print_certificate(res, "no branch/axis option exists any more")

    audit = verify(scn, res)
    print("  audit         covered %d/%d, exact-eigenvalue %d, arc violations %d, ok=%s"
          % (audit["covered"], audit["n_certified"], audit["eigen_gate_ok"],
             audit["arc_violations"], audit["ok"]))
    print("  truth         F=%.4f  centroid=(%.4f, %.4f)"
          % (scn.f_true, scn.centroid_true[0], scn.centroid_true[1]))

    # ---- 2. constant curvature: both branches survive, and we say so
    print("\n[2] constant-curvature cylinder, M=12 -- ambiguity is reported, not hidden")
    cyl = make_cylinder(M=12, delta_tot=DELTA)
    cal2 = calibrate(cyl.field)
    res2 = GCSolver(
        cyl.fresh_field(),
        SolveOptions(delta_tot=DELTA, kernel=None, c2=cal2["c2"], c3=cal2["c3"]),
    ).solve()
    _print_certificate(res2, "two separated components around q_B and q_A")
    for lo, hi in res2.c_components():
        print("    component [%.6f, %.6f]  contains q_B=%s  q_A=%s"
              % (lo, hi, lo <= 0.13 <= hi, lo <= 0.42 <= hi))

    # ---- 3. your own observations
    print("\n[3] plugging in your own field")
    Y11 = scn.field.Y11.copy()
    Y12 = scn.field.Y12.copy()
    Y22 = scn.field.Y22.copy()
    # a single bad node (2,2) is enough to break local integrability
    Y11[2, 2] += 0.05
    field = TensorField(Y11, Y12, Y22, delta_tot=DELTA)
    # priors stay on the CLEAN frame: calibrating on the corrupted one would let
    # the defect widen its own tolerance and absorb itself
    res3 = GCSolver(
        field,
        SolveOptions(delta_tot=DELTA, kernel=scn.G0, coordinates=(scn.X, scn.Y),
                     c2=cal["c2"], c3=cal["c3"], policy="abstain"),
    ).solve()
    _print_certificate(res3, "a locally inconsistent node is localised, not averaged away")
    if res3.abstained_nodes:
        cut = sorted((u // scn.M, u % scn.M) for u in res3.abstained_nodes)
        print("    abstained nodes  %s" % (cut,))
        print("    -> the healthy %d nodes keep their certified band; the overload verdict"
              % (scn.M * scn.M - len(cut)))
        print("       degrades to MUST_ABSTAIN instead of claiming safety")


if __name__ == "__main__":
    main()
