"""Where does the constant relative model gap come from? (temp script)"""
from __future__ import annotations

import numpy as np

from benchmarks import fem_generator as fg
from benchmarks.shell_fem import ShellFEM, ShellSpec


def decompose(key: str) -> None:
    spec = fg._spec(key)
    params = spec.params
    shell = ShellSpec(M=spec.M, eps_stretch=spec.eps_stretch)
    g = np.arange(spec.M) * shell.h
    X, Y = np.meshgrid(g, g, indexing="xy")
    b0 = fg.background_curvature(spec.kind, X, Y, params, mod=1.0, sign=1.0)
    fem = ShellFEM(shell, *b0)
    p_scale, _ = fg._target_scale(spec, shell, b0, [(0.5, 0.5, 1.0, 0.10)],
                                  spec.w_over_t * shell.thickness)
    G0 = fem.compliance_kernel(load_scale=0.02 * p_scale)

    print(f"--- {key}: p_scale={p_scale:.3e}")
    for tag, poses in (("centre", [(0.5, 0.5, 1.0, 0.10)]),
                       ("rand1", fg.make_poses(spec.kind, np.random.default_rng(spec.seed + 100), spec.M, (1, 2), (0.06, 0.14)))):
        p = fg._press_field(spec.M, poses, shell.h)
        p *= p_scale / max(p.max(), 1e-30)
        sol = fem.solve(p)
        q_full = fem.observe(sol, linear=False).reshape(-1)
        q_lin = fem.observe(sol, linear=True).reshape(-1)
        Gp = G0 @ p
        print(f"   {tag}: qmax_full={q_full.max():.3e} qmax_lin={q_lin.max():.3e} "
              f"Gp_range=[{Gp.min():.3e},{Gp.max():.3e}]")
        print(f"      |q_full-Gp| max={np.abs(q_full-Gp).max():.3e}   "
              f"|q_lin-Gp| max={np.abs(q_lin-Gp).max():.3e}   "
              f"|q_full-q_lin| max={np.abs(q_full-q_lin).max():.3e}")
        print(f"      nodes with Gp<0: {int((Gp < 0).sum())}/{Gp.size}  "
              f"nodes with q_full==0: {int((q_full == 0).sum())}  "
              f"nodes where Gp<0 and q_full==0: {int(((Gp < 0) & (q_full == 0)).sum())}")
        # error split by region
        e = np.abs(q_full - Gp)
        print(f"      err at Gp<0 nodes: max={e[Gp < 0].max() if (Gp<0).any() else 0:.3e}   "
              f"err at Gp>0 nodes: max={e[Gp > 0].max():.3e}")


if __name__ == "__main__":
    for k in ("A", "B"):
        decompose(k)
