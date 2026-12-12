"""Audit: does Codazzi scheme A vs B differ in *effective acceptance*?

The composite-skin run reports one ``r_safe`` (1.25) and therefore one number per
method.  That is enough to see that GC-Global never answers, but not enough to
separate the two schemes: A and B differ only in the *drift budget* ``w`` of the
graph, and a budget difference shows up as an acceptance count only through the
centroid margin.  So the comparison is run twice over a grid of ``r_safe``:

    for each regime, scheme in {A, B}, r_safe in R_SAFE_GRID:
        run every test sample, record status / verdict / F interval / margin

and the derived quantities are

* ``answered``  -- frames whose verdict is SEPARATED or COLLISION (a real answer,
  not an abstention),
* ``covered``   -- of those, how many contain ``F_true`` (false-safe = not covered),
* ``w_mean``    -- mean Codazzi edge weight: the drift budget itself,
* ``min_margin``-- the worst node margin: what the acceptance test compares against.

No calibration is shared with anything else, and no test sample enters the
calibration: this script re-uses ``calibrate_composite`` unchanged.

Run: ``python -m benchmarks.diagnostics._diag_composite_ab``
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Sequence

import numpy as np

from benchmarks.composite_generator import calibrate_composite, generate_composite_samples
from benchmarks.run_benchmarks import _run_gc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_diag_composite_ab.csv")

R_SAFE_GRID = (1.25, 2.0, 4.0, 6.0, 10.0)
SCHEMES = ("A", "B")


def run(regimes: Sequence[str] = ("A", "B", "C")) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for key in regimes:
        cal = calibrate_composite(key)
        samples, cal = generate_composite_samples(key, cal)
        test = [s for s in samples if s.split == "test"]
        print(f"[{key}] {len(test)} test frames, delta/qmax={cal.meta['delta_over_qmax']:.3f}")
        for idx, smp in enumerate(test):
            for r_safe in R_SAFE_GRID:
                for scheme in SCHEMES:
                    m = _run_gc(smp, cal, scheme, r_safe=r_safe)
                    F = float(smp.F_true)
                    covered = (m["F_lb"] is not None and m["F_ub"] is not None
                               and m["F_lb"] <= F <= m["F_ub"])
                    rows.append({
                        "regime": key, "sample_index": idx, "r_safe": r_safe,
                        "scheme": scheme,
                        "status": m["status"], "verdict": m["verdict"],
                        "answered": bool(m["answered"]),
                        "F_true": F, "F_lb": m["F_lb"], "F_ub": m["F_ub"],
                        "covered": bool(covered),
                        "false_safe": bool(m["answered"] and not covered),
                        "w_mean": m["w_mean"], "min_margin": m["w_min_margin"],
                        "n_certified": m["n_certified"], "C_width": m["C_width"],
                        "frame_ms": m["frame_ms"],
                    })
            if idx % 10 == 9 or idx == len(test) - 1:
                print(f"    [{key}] {idx + 1:2d}/{len(test)}")
    return rows


def summarize(rows: List[Dict[str, object]]) -> None:
    print("\n=== answered frames / coverage / false-safe (per regime, scheme, r_safe) ===")
    print(f"{'regime':7s}{'scheme':7s}{'r_safe':>7s}{'answered':>10s}{'covered':>9s}"
          f"{'f-safe':>8s}{'w_mean':>11s}{'min_margin':>12s}{'C_width':>11s}")
    for key in ("A", "B", "C"):
        for r_safe in R_SAFE_GRID:
            for scheme in SCHEMES:
                sub = [r for r in rows if r["regime"] == key and r["r_safe"] == r_safe
                       and r["scheme"] == scheme]
                ans = [r for r in sub if r["answered"]]
                cov = sum(1 for r in ans if r["covered"])
                fs = sum(1 for r in ans if r["false_safe"])
                w = float(np.mean([r["w_mean"] for r in sub if r["w_mean"] is not None]))
                mm = float(np.mean([r["min_margin"] for r in sub
                                    if r["min_margin"] is not None]))
                cw = float(np.mean([r["C_width"] for r in sub if r["C_width"] is not None]))
                print(f"{key:7s}{scheme:7s}{r_safe:7.2f}{len(ans):5d}/{len(sub):<4d}"
                      f"{cov:>9d}{fs:>8d}{w:>11.3e}{mm:>12.3e}{cw:>11.3e}")

    print("\n=== A vs B: budget only, or acceptance too? (r_safe = 1.25) ===")
    for key in ("A", "B", "C"):
        a = [r for r in rows if r["regime"] == key and r["scheme"] == "A" and r["r_safe"] == 1.25]
        b = [r for r in rows if r["regime"] == key and r["scheme"] == "B" and r["r_safe"] == 1.25]
        wa = float(np.mean([r["w_mean"] for r in a]))
        wb = float(np.mean([r["w_mean"] for r in b]))
        ma = float(np.mean([r["min_margin"] for r in a]))
        mb = float(np.mean([r["min_margin"] for r in b]))
        same_v = sum(1 for x, y in zip(a, b) if x["verdict"] == y["verdict"])
        same_c = sum(1 for x, y in zip(a, b) if x["n_certified"] == y["n_certified"])
        same_w = sum(1 for x, y in zip(a, b)
                     if x["C_width"] is not None and y["C_width"] is not None
                     and abs(x["C_width"] - y["C_width"]) <= 1e-12 * max(x["C_width"], 1e-300))
        print(f"  {key}: w_mean A={wa:.4e} -> B={wb:.4e} (x{wa / wb:.3f})  "
              f"min_margin A={ma:.3e} -> B={mb:.3e} (x{ma / mb:.3f})  "
              f"same verdict {same_v}/{len(a)}  same n_certified {same_c}/{len(a)}  "
              f"same C_width {same_w}/{len(a)}")

    print("\n=== post-hoc acceptance rule: answer iff F_ub / F_lb <= R ===")
    print(f"{'regime':7s}{'R':>6s}{'answered':>10s}{'covered':>9s}{'f-safe':>8s}")
    for key in ("A", "B", "C"):
        sub = [r for r in rows if r["regime"] == key and r["scheme"] == "A"
               and r["r_safe"] == 1.25]
        for R in (2.0, 3.0, 6.0, 10.0, 30.0):
            acc = [r for r in sub if r["F_lb"] and r["F_ub"] and r["F_lb"] > 0
                   and r["F_ub"] / r["F_lb"] <= R]
            cov = sum(1 for r in acc if r["covered"])
            fs = sum(1 for r in acc if r["covered"] is False)
            print(f"{key:7s}{R:6.1f}{len(acc):5d}/{len(sub):<4d}{cov:>9d}{fs:>8d}")


def main() -> None:
    rows = run()
    fields = ["regime", "sample_index", "r_safe", "scheme", "status", "verdict",
              "answered", "F_true", "F_lb", "F_ub", "covered", "false_safe",
              "w_mean", "min_margin", "n_certified", "C_width", "frame_ms"]
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote", OUT, f"({len(rows)} rows)")
    summarize(rows)


if __name__ == "__main__":
    main()
