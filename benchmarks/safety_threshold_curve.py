"""Physical safety threshold scan on the composite skin (regimes A and B).

Task 3 separates two objects that used to be conflated:

* the *separation band* rule ``F_UB / F_LB <= r_safe`` (a dimensionless
  statement about how tight the certified interval is relative to itself);
* the *physical safety* decision at a load limit ``F_safe`` (same units as
  ``F``), implemented by :func:`gcglobal.downstream.certify_safety_threshold`:

      F_UB <= F_safe   ->  CERTIFIED_SAFE
      F_LB >  F_safe   ->  CERTIFIED_UNSAFE
      otherwise        ->  ABSTAIN

For each test frame the threshold is swept through
``F_safe / F_true in {0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0}``.  Thresholds
below the true force (``s < 1``) are truly *unsafe* states; thresholds above it
are truly safe.  Reported per threshold:

* ``accept_rate``         fraction of frames certified SAFE;
* ``unsafe_detect_rate``  fraction of the truly-unsafe frames detected
                          (``N/A`` when the threshold leaves none);
* ``abstain_rate``        fraction abstaining;
* ``false_safe_rate``     fraction of the *accepted* frames that are actually
                          unsafe (``N/A`` when nothing is accepted, exactly as
                          required -- never a fabricated 0).

Output: ``benchmarks/safety_threshold_curve.csv`` (new file; no existing
benchmark CSV is touched).  Run: ``python -m benchmarks.safety_threshold_curve``
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Sequence

import numpy as np

from benchmarks.composite_generator import (
    calibrate_composite,
    generate_composite_samples,
)
from gcglobal import GCSolver, SolveOptions
from gcglobal.downstream import certify_safety_threshold
from gcglobal.tensors import TensorField

HERE = os.path.dirname(os.path.abspath(__file__))

THRESHOLD_RATIOS = (0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)

FIELDS = [
    "regime", "F_safe_over_F_true", "n_frames", "n_covered",
    "n_accept_safe", "n_certified_unsafe", "n_abstain",
    "accept_rate", "unsafe_detect_rate", "abstain_rate", "false_safe_rate",
    "n_truly_unsafe", "n_false_safe", "n_truly_safe", "false_alarm_rate",
    "note",
]


def _bands(key: str) -> List[Dict[str, float]]:
    """Certified force bands of the current (layered) solver on the test split."""
    cal = calibrate_composite(key)
    samples, cal = generate_composite_samples(key, cal)
    test = [s for s in samples if s.split == "test"]
    out: List[Dict[str, float]] = []
    for idx, smp in enumerate(test):
        M = smp.Y11.shape[0]
        field = TensorField(smp.Y11, smp.Y12, smp.Y22,
                            delta_tot=cal.delta_tot, h=1.0 / (M - 1))
        res = GCSolver(
            field,
            SolveOptions(
                delta_tot=cal.delta_tot, kernel=cal.G0, coordinates=smp.xy,
                c2=cal.c2, c3=cal.c3, scheme="A", policy="abstain", r_safe=1.25,
            ),
        ).solve()
        fb = res.downstream.force if res.downstream is not None else None
        out.append({
            "sample_index": idx,
            "F_true": float(smp.F_true),
            "F_lb": None if fb is None else fb.f_lb,
            "F_ub": None if fb is None else fb.f_ub,
            "status": res.status,
        })
    return out


def sweep(regime: str, bands: Sequence[Dict[str, float]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    n_frames = len(bands)
    covered = sum(
        1 for b in bands
        if b["F_lb"] is not None and b["F_lb"] <= b["F_true"] <= b["F_ub"]
    )
    for s in THRESHOLD_RATIOS:
        n_accept = n_unsafe = n_abstain = 0
        n_truly_unsafe = n_false_safe = n_truly_safe = 0
        for b in bands:
            f_true = b["F_true"]
            f_safe = s * f_true
            v = certify_safety_threshold(b["F_lb"], b["F_ub"], f_safe)
            truly_unsafe = f_true > f_safe
            if truly_unsafe:
                n_truly_unsafe += 1
            else:
                n_truly_safe += 1
            if v == "CERTIFIED_SAFE":
                n_accept += 1
                if truly_unsafe:
                    n_false_safe += 1
            elif v == "CERTIFIED_UNSAFE":
                n_unsafe += 1
            else:
                n_abstain += 1
        accept_rate = n_accept / n_frames
        abstain_rate = n_abstain / n_frames
        detect = (n_unsafe / n_truly_unsafe) if n_truly_unsafe > 0 else "N/A"
        false_safe = (n_false_safe / n_accept) if n_accept > 0 else "N/A"
        false_alarm = (n_unsafe / n_truly_safe) if n_truly_safe > 0 else "N/A"
        note = ""
        if n_accept == 0:
            note = "no CERTIFIED_SAFE decisions; false-safe rate undefined (N/A)"
        rows.append({
            "regime": regime,
            "F_safe_over_F_true": s,
            "n_frames": n_frames,
            "n_covered": covered,
            "n_accept_safe": n_accept,
            "n_certified_unsafe": n_unsafe,
            "n_abstain": n_abstain,
            "accept_rate": accept_rate,
            "unsafe_detect_rate": detect,
            "abstain_rate": abstain_rate,
            "false_safe_rate": false_safe,
            "n_truly_unsafe": n_truly_unsafe,
            "n_false_safe": n_false_safe,
            "n_truly_safe": n_truly_safe,
            "false_alarm_rate": false_alarm,
            "note": note,
        })
    return rows


def main(regimes: Sequence[str] = ("A", "B")) -> None:
    all_rows: List[Dict[str, object]] = []
    for key in regimes:
        bands = _bands(key)
        all_rows.extend(sweep(key, bands))
        print(f"[{key}] swept {len(bands)} test frames")

    path = os.path.join(HERE, "safety_threshold_curve.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
    print("wrote", path, f"({len(all_rows)} rows)")

    print("\n=== physical safety threshold scan (composite skin, test split) ===")
    print(f"{'regime':6s}{'F_safe/FT':>10s}{'accept':>8s}{'detect':>8s}"
          f"{'abstain':>8s}{'falseSafe':>10s}{'n_acc':>6s}{'n_uns':>6s}")
    for r in all_rows:
        f = lambda v: ("  N/A  " if isinstance(v, str) else f"{v:.3f}")
        print(f"{r['regime']:6s}{r['F_safe_over_F_true']:>10.1f}"
              f"{f(r['accept_rate']):>8s}{f(r['unsafe_detect_rate']):>8s}"
              f"{f(r['abstain_rate']):>8s}{f(r['false_safe_rate']):>10s}"
              f"{r['n_accept_safe']:>6d}{r['n_certified_unsafe']:>6d}")


if __name__ == "__main__":
    main()
