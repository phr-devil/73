"""Is G0 consistent with one linear solve on the same tangent? (temp script)"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from benchmarks import fem_generator as fg
from benchmarks.shell_fem import ShellFEM, ShellSpec, ShellSolution


def check(key: str) -> None:
    spec = fg._spec(key)
    shell = ShellSpec(M=spec.M, eps_stretch=spec.eps_stretch)
    g = np.arange(spec.M) * shell.h
    X, Y = np.meshgrid(g, g, indexing="xy")
    b0 = fg.background_curvature(spec.kind, X, Y, spec.params, mod=1.0, sign=1.0)
    fem = ShellFEM(shell, *b0)
    p_scale, _ = fg._target_scale(spec, shell, b0, [(0.5, 0.5, 1.0, 0.10)],
                                  spec.w_over_t * shell.thickness)
    G0 = fem.compliance_kernel(load_scale=0.02 * p_scale)

    poses = [(0.5, 0.5, 1.0, 0.10)]
    p = fg._press_field(spec.M, poses, shell.h)
    p *= p_scale / max(p.max(), 1e-30)

    # one linear solve on the zero-load tangent
    free = fem.free
    K = fem.linear_stiffness()
    f = np.zeros(fem.ndof)
    f[6 * np.arange(fem.n_nodes) + 2] = p
    qlin = np.zeros(fem.ndof)
    qlin[free] = sla.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
    sol_lin = ShellSolution(q=qlin, p=p, iterations=1, residual=0.0, converged=True)

    q_obs_lin = fem.observe(sol_lin, diffuse=True, linear=True).reshape(-1)
    Gp = G0 @ p
    print(f"--- {key}")
    print(f"    |observe(linear solve) - G0 p| max = {np.abs(q_obs_lin - Gp).max():.3e}   "
          f"rel = {np.abs(q_obs_lin - Gp).max() / np.abs(Gp).max():.3e}")

    sol = fem.solve(p)
    q_true = fem.observe(sol).reshape(-1)
    q_linobs = fem.observe(sol, linear=True).reshape(-1)
    dq = np.abs(sol.q - qlin)[np.abs(sol.q - qlin) > 0]
    print(f"    |q_nl - q_lin| max = {np.abs(sol.q - qlin).max():.3e}  "
          f"(|q_lin| max = {np.abs(qlin).max():.3e}, ratios "
          f"{np.median(np.abs(sol.q - qlin)[free] / np.maximum(np.abs(qlin[free]), 1e-300)):.3e} median)")
    # scalar best fit of G0 p onto truth
    alpha = float((Gp @ q_true) / (Gp @ Gp))
    print(f"    best scalar alpha = {alpha:.6f}   residual after scaling "
          f"= {np.abs(alpha * Gp - q_true).max() / q_true.max():.4f} (rel to qmax)")
    print(f"    node-wise truth/Gp ratio: min={np.min(q_true/np.maximum(Gp,1e-300)):.3f} "
          f"median={np.median(q_true/np.maximum(Gp,1e-300)):.3f} max={np.max(q_true/np.maximum(Gp,1e-300)):.3f}")
    idx = np.argsort(-q_true)[:5]
    print("    top nodes: truth vs Gp ")
    for i in idx:
        print(f"      node {i:2d} (i={i//spec.M}, j={i%spec.M})  truth={q_true[i]:.4e}  Gp={Gp[i]:.4e}  "
              f"ratio={q_true[i]/max(Gp[i],1e-300):.3f}")


if __name__ == "__main__":
    for k in ("A", "B"):
        check(k)
