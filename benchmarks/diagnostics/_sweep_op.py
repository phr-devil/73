"""Calibration report for the three regimes (temp script)."""
from __future__ import annotations

import numpy as np

from benchmarks.fem_generator import calibrate

for key in ("A", "B", "C"):
    c = calibrate(key)
    m = c.meta
    print(f"=== {key}  M_fem={m['M_fem']} M_obs={m['M_obs']} n_obs={m['n_obs']}")
    print(f"    p_scale={c.p_scale:.3e}  w/t={c.w_over_t_achieved:.3f}")
    print(f"    G0: neg_fraction={m['kernel_negative_fraction']:.3f}  "
          f"flat_ratio={m['flat_kernel_ratio']:.3f}")
    print(f"    gap={c.model_gap:.4e}  delta={c.delta_tot:.4e}  qmax={c.eigen_bracket[1]:.4e}")
    print(f"    gap/qmax={c.model_gap / c.eigen_bracket[1]:.3f}  "
          f"delta/qmax={m['delta_over_qmax']:.3f}")
    print(f"    superposition defect={m['superposition_defect']:.4e} "
          f"({m['superposition_over_gap']:.2f} of gap)")
    print(f"    q range [{c.eigen_bracket[0]:.3e}, {c.eigen_bracket[1]:.3e}]  "
          f"c2={c.c2:.3e} c3={c.c3:.3e}")
