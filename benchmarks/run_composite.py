"""Six-method audit on the *composite* electronic-skin benchmark.

Same protocol as :mod:`benchmarks.run_benchmarks` -- same shared offline
calibration pool, same ``G0``/``delta_tot`` object handed to every method, same
truth (the applied contact load), same reported metrics -- on the composite
specimen (backplate + soft elastomer layer) instead of the bare shell.

The two questions this run answers:

1. does ``GC-Global`` reach a **non-trivial** certification here -- ``F_LB > 0``,
   low abstention, 0 % false-safe, tight band -- on a specimen where the answer
   is not geometrically excluded?
2. does scheme ``A`` and scheme ``B`` of the Codazzi stencil differ in *effective
   acceptance* on a real continuum field with curvature inflection points?

Run: ``python -m benchmarks.run_composite``
"""

from __future__ import annotations

import csv
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from benchmarks.composite_generator import (
    COMPOSITE_NOTE,
    calibrate_composite,
    generate_composite_samples,
)
from benchmarks.run_benchmarks import (
    RAW_FIELDS,
    SUMMARY_FIELDS,
    _run_gc,
    _run_mlp,
    _run_nls,
    _score,
    build_mlps,
    models_meta,
    summarize,
)

HERE = os.path.dirname(os.path.abspath(__file__))

COMPOSITE_EXTRA_FIELDS = [
    "lambda1_over_qmax", "lambda1_over_delta", "composite",
    "F_lb_positive", "delta_over_qmax_cal", "domain_over_clean",
]

COMPOSITE_RAW_FIELDS = RAW_FIELDS + COMPOSITE_EXTRA_FIELDS


def run_composite_regime(key: str, verbose: bool = True) -> Tuple[List[Dict[str, object]], object]:
    """One regime of the composite benchmark, seven methods, one protocol."""
    cal = calibrate_composite(key)
    samples, cal = generate_composite_samples(key, cal)
    pool = [s for s in samples if s.split == "calib"]
    test = [s for s in samples if s.split == "test"]
    if verbose:
        print(f"[{key}] composite: pool={len(pool)} test={len(test)}  "
              f"delta/qmax={cal.meta['delta_over_qmax']:.3f} "
              f"lambda1/qmax={cal.meta['lambda1_over_qmax']:.3f} "
              f"clean_gap={cal.meta['model_gap_clean_over_qmax']:.2e} "
              f"domain/clean={cal.meta['domain_over_clean']:.0f}x "
              f"({COMPOSITE_NOTE})")

    t0 = time.perf_counter()
    models = build_mlps(pool, seed=20261212 + ord(key) + 7)
    if verbose:
        print(f"[{key}] MLP family fitted in {time.perf_counter() - t0:.1f}s "
              f"(ID n_fit={models['MLP-ID'].n_fit}, OOD n_fit={models['MLP-OOD'].n_fit})")

    rows: List[Dict[str, object]] = []
    for idx, smp in enumerate(test):
        preds = {
            "GC-A": _run_gc(smp, cal, "A"),
            "GC-B": _run_gc(smp, cal, "B"),
            "NLS": _run_nls(smp, cal),
            "MLP-OOD": _run_mlp(smp, models["MLP-OOD"]),
            "MLP-ID": _run_mlp(smp, models["MLP-ID"]),
            "MLP-CF95": _run_mlp(smp, models["MLP-CF"], level=0.95),
            "MLP-CF99": _run_mlp(smp, models["MLP-CF"], level=0.99),
        }
        xc, yc = smp.centroid_true
        scored: Dict[str, Dict[str, object]] = {}
        for name, m in preds.items():
            base = {
                "regime": key,
                "method": name,
                "sample_index": idx,
                "split": smp.split,
                "adversarial": smp.adversarial,
                "seed": smp.seed,
                "curvature_mod": smp.meta["curvature_mod"],
                "curvature_sign": smp.meta["curvature_sign"],
                "eps_stretch": smp.meta["eps_stretch"],
                "w_over_t": smp.meta["w_over_t"],
                "n_contact_nodes": smp.meta["n_contact_nodes"],
                "F_true": smp.F_true,
                "xc_true": xc,
                "yc_true": yc,
                "model_residual_over_delta": smp.meta["model_residual_over_delta"],
                "q_clean_max": smp.meta["q_clean_max"],
                "lambda1_over_qmax": smp.meta["lambda1_over_qmax"],
                "lambda1_over_delta": smp.meta["lambda1_over_delta"],
                "composite": True,
                "delta_over_qmax_cal": cal.meta["delta_over_qmax"],
                "domain_over_clean": cal.meta["domain_over_clean"],
            }
            base.update(m)
            base.update(_score(m, smp))
            base["F_lb_positive"] = bool(m["F_lb"] is not None and m["F_lb"] > 0.0)
            scored[name] = base
            rows.append(base)
        if verbose and (idx % 10 == 9 or idx == len(test) - 1):
            ga = scored["GC-A"]
            print(f"    [{key}] {idx + 1:2d}/{len(test)}  GC-A {ga['status']:12s} "
                  f"F_lb={ga['F_lb']} F_w={ga['F_width_rel']} verdict={ga['verdict']}")
    return rows, cal


def main(regimes: Sequence[str] = ("A", "B", "C")) -> None:
    all_rows: List[Dict[str, object]] = []
    cals = []
    for key in regimes:
        rows, cal = run_composite_regime(key)
        all_rows.extend(rows)
        cals.append(cal)

    summary = summarize(all_rows)
    for r in summary:
        r["composite"] = True
    _write(os.path.join(HERE, "composite_raw_results.csv"), all_rows, COMPOSITE_RAW_FIELDS)
    _write(os.path.join(HERE, "composite_results_summary.csv"), summary,
           SUMMARY_FIELDS + ["composite"])

    print("\n=== composite skin: summary (test split) ===")
    print(f"{'regime':7s}{'method':9s}{'cov':>7s}{'f-safe':>8s}{'abst':>7s}"
          f"{'widthF':>9s}{'F_lb>0':>8s}{'sep':>6s}{'ms':>8s}")
    for r in summary:
        sub = [x for x in all_rows if x["regime"] == r["regime"] and x["method"] == r["method"]]
        pos = sum(1 for x in sub if x["F_lb_positive"])
        sep = sum(1 for x in sub if x["verdict"] == "SEPARATED")
        f = (lambda v, fmt="{:.3f}": "  NA  " if v is None else fmt.format(v))
        print(f"{r['regime']:7s}{r['method']:9s}{f(r['coverage']):>7s}"
              f"{f(r['false_safe']):>8s}{f(r['abstain_rate']):>7s}"
              f"{f(r['width_F'], '{:.2f}'):>9s}{pos:>8d}{sep:>6d}"
              f"{f(r['ms_frame'], '{:.1f}'):>8s}")

    print("\ncalibration ledger:")
    for key, cal in zip(regimes, cals):
        m = cal.meta
        print(f"  {key}: delta/qmax={m['delta_over_qmax']:.3f}  "
              f"lambda1/qmax={m['lambda1_over_qmax']:.3f}  "
              f"clean_gap/qmax={m['model_gap_clean_over_qmax']:.2e}  "
              f"domain_gap/qmax={m['domain_residual_max'] / max(cal.q_target, 1e-300):.3f}  "
              f"kernel_min={m['kernel_min']:.3f}  curl={cal.curl_report['healthy']}")


def _write(path: str, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("wrote", path, f"({len(rows)} rows)")


if __name__ == "__main__":
    main()
