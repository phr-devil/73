"""Is the force LP really unbounded, and why? (temp script)"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from benchmarks.fem_generator import calibrate, generate_samples
from gcglobal import GCSolver, SolveOptions
from gcglobal.tensors import TensorField

cal = calibrate("A")
samples, cal = generate_samples("A", cal)
smp = samples[0]
M = smp.Y11.shape[0]
g = np.arange(M) / (M - 1)
X, Y = np.meshgrid(g, g, indexing="xy")
f = TensorField(smp.Y11, smp.Y12, smp.Y22, delta_tot=cal.delta_tot)
r = GCSolver(f, SolveOptions(delta_tot=cal.delta_tot, kernel=cal.G0, coordinates=(X, Y),
                             c2=cal.c2, c3=cal.c3, policy="abstain", r_safe=1.25)).solve()
lo = np.array([np.nan if c.q_lb is None else float(c.q_lb) for c in r.node_certs])
hi = np.array([np.nan if c.q_ub is None else float(c.q_ub) for c in r.node_certs])
G = cal.G0
n = G.shape[1]
print("G diagonal: min=%.3e  n_nonpos=%d" % (G.diagonal().min(), int((G.diagonal() <= 0).sum())))
print("q_lb: n_zero=%d/%d   q_ub: max=%.3e" % (int((lo <= 0).sum()), n, np.nanmax(hi)))

# recession test: max sum d s.t. G d <= 0, d >= 0, sum d <= 1
A_ub = np.vstack([G, np.ones((1, n))])
b_ub = np.concatenate([np.zeros(n), [1.0]])
res = linprog(-np.ones(n), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
print("recession LP status:", res.status, "max sum d =", None if res.x is None else float(-res.fun))

# which rows of G are entirely non-positive?
neg_rows = [i for i in range(n) if (G[i] <= 1e-15).all()]
print("rows of G entirely <= 0:", neg_rows)
# column-whole-nonpositive
neg_cols = [j for j in range(n) if (G[:, j] <= 1e-15).all()]
print("columns of G entirely <= 0:", neg_cols)

# with the true box, is the LP really unbounded? reproduce exactly
A2 = np.vstack([G, -G])
b2 = np.concatenate([hi, -lo])
low = linprog(np.ones(n), A_ub=A2, b_ub=b2, bounds=(0, None), method="highs")
print("force min:", low.status, low.message[:60] if low.status else float(low.fun))
high = linprog(-np.ones(n), A_ub=A2, b_ub=b2, bounds=(0, None), method="highs")
print("force max:", high.status, high.message[:60] if high.status else float(-high.fun))
if high.status == 3:
    y = high.x if high.x is not None else None
    print("  HiGHS returned a ray? ", y is not None)
