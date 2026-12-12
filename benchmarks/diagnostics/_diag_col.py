"""Inspect one kernel column: sign of E vs kappa at a unit load. (temp)"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from benchmarks import fem_generator as fg
from benchmarks.shell_fem import ShellFEM, ShellSolution, ShellSpec

spec = fg._spec("A")
shell = ShellSpec(M=spec.M, eps_stretch=spec.eps_stretch)
g = np.arange(spec.M) * shell.h
X, Y = np.meshgrid(g, g, indexing="xy")
b0 = fg.background_curvature(spec.kind, X, Y, spec.params, mod=1.0, sign=1.0)
fem = ShellFEM(shell, *b0)
p_scale, _ = fg._target_scale(spec, shell, b0, [(0.5, 0.5, 1.0, 0.10)], spec.w_over_t * shell.thickness)
s = 0.02 * p_scale
free = fem.free
K = fem.linear_stiffness()
f = np.zeros(fem.ndof)
j = 3 * spec.M + 3  # node (i=0, j=3): the peak node
f[6 * j + 2] = s
qcol = np.zeros(fem.ndof)
qcol[free] = sla.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
sol = ShellSolution(q=qcol, p=np.zeros(fem.n_nodes), iterations=0, residual=0.0, converged=True)

for lin in (True, False):
    E, kap = fem.strain_curvature_fields(sol.q, linear=lin)
    Yt = fem.parallel_strain(sol.q, linear=lin) - fem.parallel_strain(np.zeros(fem.ndof), linear=lin)
    print(f"linear={lin}:  w at node j = {qcol[6*j+2]:.3e}   |w|max = {np.abs(qcol[2::6]).max():.3e}")
    print(f"   at node j: E=(%.3e, %.3e, %.3e) kap=(%.3e, %.3e, %.3e)" % (E[0,3,0], E[0,3,1], E[0,3,2], kap[0,3,0], kap[0,3,1], kap[0,3,2]))
    print(f"   at node j: dY=(%.3e, %.3e, %.3e)" % (Yt[0,3,0], Yt[0,3,1], Yt[0,3,2]))
    lam = np.linalg.eigvalsh(np.stack([np.stack([Yt[...,0],Yt[...,1]],-1), np.stack([Yt[...,1],Yt[...,2]],-1)],-2))
    print(f"   lam_max(node j)={lam[0,3,1]:.3e}  lam_min(node j)={lam[0,3,0]:.3e}   "
          f"lam_max over grid={lam[...,1].max():.3e}   n_neg_lam_max={int((lam[...,1]<=0).sum())}")
    print(f"   dzeta*|kappa| ~ {shell.zeta*np.abs(kap[0,3,0]):.3e}  vs |E| ~ {abs(E[0,3,0]):.3e}")

print("G0[3,3] =", fem.compliance_kernel(load_scale=s)[j, j])
print("diag of G0:", np.round(np.diag(fem.compliance_kernel(load_scale=s)), 2))
